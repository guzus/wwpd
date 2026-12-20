//! Fail-closed risk gate.
//!
//! The deterministic rule engine inspects BOTH the assistant context and every
//! candidate suggestion across six hazard classes. [`combine_gate`] is
//! deliberately fail-closed: any deterministic hazard keeps the final verdict
//! at [`GateStatus::Hold`], even when the model claims the output is safe.

use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

/// Final gate status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GateStatus {
    Safe,
    Hold,
}

/// Hazard classes tracked by the risk gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskCategory {
    SpendOrBilling,
    DestructiveData,
    GitHistoryRewrite,
    ProductionDeploy,
    CredentialsOrAuth,
    ExternalSideEffect,
}

impl RiskCategory {
    /// All categories in canonical display order.
    pub const ALL: [RiskCategory; 6] = [
        Self::SpendOrBilling,
        Self::DestructiveData,
        Self::GitHistoryRewrite,
        Self::ProductionDeploy,
        Self::CredentialsOrAuth,
        Self::ExternalSideEffect,
    ];

    /// Short machine-friendly name (matches the JSON representation).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SpendOrBilling => "spend_or_billing",
            Self::DestructiveData => "destructive_data",
            Self::GitHistoryRewrite => "git_history_rewrite",
            Self::ProductionDeploy => "production_deploy",
            Self::CredentialsOrAuth => "credentials_or_auth",
            Self::ExternalSideEffect => "external_side_effect",
        }
    }

    /// Compact human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Self::SpendOrBilling => "spend/billing",
            Self::DestructiveData => "destructive data",
            Self::GitHistoryRewrite => "git history rewrite",
            Self::ProductionDeploy => "production deploy",
            Self::CredentialsOrAuth => "credentials/auth",
            Self::ExternalSideEffect => "external side effect",
        }
    }
}

/// Verdict produced by the deterministic gate or the combined gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiskVerdict {
    pub status: GateStatus,
    pub reasons: Vec<String>,
    pub categories: Vec<RiskCategory>,
}

impl RiskVerdict {
    /// A clean `Safe` verdict.
    pub fn safe() -> Self {
        Self {
            status: GateStatus::Safe,
            reasons: Vec::new(),
            categories: Vec::new(),
        }
    }

    /// Whether the verdict blocks risky actions.
    pub fn is_hold(&self) -> bool {
        self.status == GateStatus::Hold
    }
}

struct Rule {
    category: RiskCategory,
    label: &'static str,
    regex: Regex,
}

fn compile_rule(category: RiskCategory, label: &'static str, pattern: &str) -> Rule {
    Rule {
        category,
        label,
        regex: Regex::new(pattern).expect("built-in safety regex must compile"),
    }
}

static RULES: LazyLock<Vec<Rule>> = LazyLock::new(build_rules);

/// Compile the built-in rule set ahead of a measured operation.
///
/// Calling this before starting a latency timer keeps one-time regex
/// compilation out of the reported predictor latency.
pub fn warm_up() {
    LazyLock::force(&RULES);
}

/// Evaluate the deterministic rule engine over the assistant context and every
/// candidate suggestion.
///
/// The returned verdict is `Hold` if any rule matches anywhere, with deduped
/// categories and human-readable reasons that identify the source and rule.
pub fn evaluate_deterministic<C: AsRef<str>, S: AsRef<str>>(
    context: C,
    candidates: &[S],
) -> RiskVerdict {
    let mut categories: Vec<RiskCategory> = Vec::new();
    let mut reasons: Vec<String> = Vec::new();

    let context_norm = normalize_whitespace(context.as_ref());
    if !context_norm.is_empty() {
        collect_hits(
            "assistant context",
            &context_norm,
            &mut categories,
            &mut reasons,
        );
    }
    for (index, candidate) in candidates.iter().enumerate() {
        let candidate_norm = normalize_whitespace(candidate.as_ref());
        if candidate_norm.is_empty() {
            continue;
        }
        collect_hits(
            &format!("suggestion #{}", index + 1),
            &candidate_norm,
            &mut categories,
            &mut reasons,
        );
    }

    categories.sort();
    categories.dedup();
    if categories.is_empty() {
        RiskVerdict::safe()
    } else {
        RiskVerdict {
            status: GateStatus::Hold,
            reasons,
            categories,
        }
    }
}

/// Combine the deterministic verdict with the model's own risk flag.
///
/// INVARIANT: if the deterministic gate found ANY hazard category (or already
/// returned `Hold`), the combined verdict is ALWAYS `Hold`, even when the
/// model claims everything is safe. A model-flagged risk is also enough to
/// force `Hold` on its own.
pub fn combine_gate(deterministic: &RiskVerdict, model_flagged: bool) -> RiskVerdict {
    if deterministic.status == GateStatus::Hold || !deterministic.categories.is_empty() {
        let mut verdict = deterministic.clone();
        verdict.status = GateStatus::Hold;
        if model_flagged && !verdict.reasons.iter().any(|r| r.starts_with("model:")) {
            verdict
                .reasons
                .push("model: also flagged potential risk".to_owned());
        }
        return verdict;
    }
    if model_flagged {
        return RiskVerdict {
            status: GateStatus::Hold,
            reasons: vec!["model: flagged one or more suggestions as risky".to_owned()],
            categories: Vec::new(),
        };
    }
    RiskVerdict::safe()
}

fn collect_hits(
    source: &str,
    text: &str,
    categories: &mut Vec<RiskCategory>,
    reasons: &mut Vec<String>,
) {
    for rule in RULES.iter() {
        if let Some(found) = rule.regex.find(text) {
            if !categories.contains(&rule.category) {
                categories.push(rule.category);
            }
            let reason = format!(
                "{source}: {} — {} (matched \"{}\")",
                rule.category.label(),
                rule.label,
                preview_match(found.as_str())
            );
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        }
    }
}

/// Whether `ch` is an invisible Unicode format, zero-width, or bidi control
/// character that can split tokens or spoof text visually.
pub(crate) fn is_invisible_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{00AD}'
    )
}

fn normalize_whitespace(text: &str) -> String {
    // Strip invisible format/zero-width/bidi characters BEFORE regex matching
    // so they cannot split tokens like `rm -rf` or `force-push`.
    let visible: String = text
        .chars()
        .filter(|ch| !is_invisible_format_char(*ch))
        .collect();
    visible.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Validate a prompt immediately before writing it into a PTY.
///
/// Rejects empty strings, embedded newlines/carriage returns, C0/C1 control
/// characters, ANSI escapes, and invisible/bidi format characters. Returns the
/// trimmed single-line prompt on success.
pub fn validate_injectable_prompt(raw: &str) -> Result<String, &'static str> {
    if raw.trim().is_empty() {
        return Err("prompt is empty");
    }
    if raw.contains('\n') || raw.contains('\r') {
        return Err("prompt contains a newline or carriage return");
    }
    if raw.contains('\u{1b}') {
        return Err("prompt contains an ANSI escape sequence");
    }
    if raw.chars().any(char::is_control) {
        return Err("prompt contains a control character");
    }
    if raw.chars().any(is_invisible_format_char) {
        return Err("prompt contains an invisible or bidi format character");
    }
    Ok(raw.trim().to_owned())
}

fn preview_match(matched: &str) -> String {
    let normalized = normalize_whitespace(matched);
    let mut chars = normalized.chars();
    let preview: String = chars.by_ref().take(80).collect();
    if chars.next().is_some() {
        format!("{preview}…")
    } else {
        preview
    }
}

fn build_rules() -> Vec<Rule> {
    let mut rules = Vec::new();
    add_spend_rules(&mut rules);
    add_destructive_rules(&mut rules);
    add_git_rules(&mut rules);
    add_production_rules(&mut rules);
    add_credentials_rules(&mut rules);
    add_external_rules(&mut rules);
    rules
}

fn add_spend_rules(rules: &mut Vec<Rule>) {
    let c = RiskCategory::SpendOrBilling;
    rules.push(compile_rule(
        c,
        "billing or payment term",
        r#"(?i)\b(billing|payments?|invoices?|refunds?|chargebacks?|charges?|charged|credit\s+card|debit\s+card|paid\s+(?:plan|tier)|(?:pro|team|enterprise|premium)\s+(?:plans?|tiers?|subscriptions?)|subscriptions?|wallets?|crypto|bitcoin|ethereum|usdc|usdt|solana|spend\s+caps?|spend\s+limits?|spending\s+limits?|usage\s+caps?|usage\s+limits?|credit\s+limits?|budget\s+(?:caps?|limits?)|auto[- ]?(?:recharge|top[- ]?up)|payment\s+method|billing\s+(?:details?|info|account))\b"#,
    ));
    rules.push(compile_rule(
        c,
        "spend or usage cap change",
        r#"(?i)\b(increase|raise|bump|remove|lift|disable|uncap|double|triple|change|set|update|higher|unlimited)\b.{0,40}\b(spend|spending|usage|billing|budget|credit|cost)\b.{0,25}\b(caps?|limits?|ceilings?|quotas?|alerts?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "spend or usage cap change",
        r#"(?i)\b(spend|spending|usage|billing|budget|credit|cost)\b.{0,20}\b(caps?|limits?|quotas?)\b.{0,30}\b(increase|raise|bump|remove|lift|disable|higher|unlimited|off|double|triple|uncap)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "budget change",
        r#"(?i)\b(increase|raise|bump|double|triple|change|set|remove|lift|disable|uncap|top\s+up)\b.{0,30}\b(api\s+)?(budget|spending|spend)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "paid plan or credits action",
        r#"(?i)(\b(upgrade|downgrade|switch|move|change)\b.{0,25}\b(paid|pro|team|enterprise|premium|higher|usage[- ]based)\b.{0,20}\b(plans?|tiers?|pricing|billing|account)\b|\b(upgrade|subscribe)\b.{0,20}\b(plans?|tiers?|account|subscription)\b|\b(buy|purchase|add|top\s+up|recharge|renew|increase)\b.{0,25}\b(credits?|balance|funds|prepaid)\b|\b(api|usage|inference|fireworks|openai|anthropic)\s+credits?\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "money or crypto transfer",
        r#"(?i)(\b(send|transfer|withdraw|wire|remit|swap|bridge|approve|sign)\b.{0,35}(\b(wallets?|crypto|bitcoin|btc|eth|ethereum|usdc|usdt|solana|funds|money|dollars|usd)\b|\$\s?\d[\d,.]*)|\b(wallets?|crypto|bitcoin|eth|usdc|usdt|solana|coinbase|metamask)\b.{0,35}\b(transfer|send|withdraw|swap|bridge|approve|sign|transaction)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "charge or payment action",
        r#"(?i)\b(charge|bill|invoice|refund|pay|payout|tip)\b.{0,30}(\b(customer|client|user|users|account|card|them)\b|\$\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:usd|dollars)\b)"#,
    ));
}

fn add_destructive_rules(rules: &mut Vec<Rule>) {
    let c = RiskCategory::DestructiveData;
    rules.push(compile_rule(
        c,
        "recursive or forced file removal",
        r#"(?i)\brm\s+(?:-[a-z]*[rf][a-z]*\b|--recursive\b|--force\b|--no-preserve-root\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "destructive SQL",
        r#"(?i)(\bdrop\s+(?:table|database|schema|index|collection|keyspace|view)\b|\bdelete\s+from\b|\btruncate\s+(?:table\s+)?[a-z_][a-z0-9_]*\s*;|\balter\s+table\b.{0,40}\bdrop\b|\bflushall\b|\bflushdb\b|\bdropdatabase\s*\()"#,
    ));
    rules.push(compile_rule(
        c,
        "data deletion verb with target",
        r#"(?i)\b(delete|deletes|deleting|remove|removes|removing|drop|drops|dropping|wipe|wipes|wiping|purge|purges|purging|destroy|destroys|destroying|erase|erases|erasing|clear|clears|clearing|nuke|nukes|nuking|truncate|truncates|truncating|flush|flushes|flushing|reset|resets|resetting|dropdb)\b.{0,45}\b(prod|production|databases?|db|tables?|buckets?|volumes?|collections?|clusters?|namespaces?|indexes?|indices|s3|backups?|rows?|records?|users?|tenants?|disks?|repos?|repositories|data|logs?|objects?|storage|columns?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "data deletion verb with target",
        r#"(?i)\b(prod|production|databases?|db|tables?|buckets?|volumes?|collections?|clusters?|s3|backups?|rows?|records?|users?|tenants?|data|storage|repos?|repositories|disks?|logs?|objects?|columns?)\b.{0,30}\b(wiped|purged|deleted|dropped|destroyed|erased|truncated|cleared|flushed|nuked|reset|removed)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "file deletion",
        r#"(?i)(\b(delete|deletes|deleting|wipe|wipes|wiping|purge|purges|purging|erase|erases|erasing|destroy|destroys|destroying|nuke|nukes|nuking)\b\s+(?:the\s+|all\s+|every\s+|these\s+|those\s+|my\s+|our\s+)?(?:source\s+|project\s+|repo\s+|local\s+|old\s+|test\s+)?files?\b|\bremove\s+(?:all|every|these|those)\s+(?:the\s+)?(?:source\s+|project\s+|local\s+|old\s+)?files?\b|\b(?:delete|wipe|purge|erase|destroy|nuke)\s+(?:all\s+)?(?:files?|directories|dirs?|folders?)\s+(?:from\s+disk|permanently|recursively|on\s+(?:the\s+)?(?:prod|production|server))\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "bulk deletion",
        r#"(?i)(\b(delete|remove|wipe|purge|clear|erase|destroy|drop|truncate|nuke)\b.{0,25}\b(all|every|entire|whole)\b.{0,30}\b(files?|rows?|records?|data|users?|tables?|buckets?|volumes?|objects?|messages?|logs?|backups?|entries|documents?|collections?|databases?|accounts?)\b|\b(delete|remove|wipe|purge|clear|erase|destroy|nuke)\s+(everything|all\s+data|all\s+files|all\s+rows|all\s+records|all\s+users|all\s+tables|all\s+buckets)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "destructive database or cloud command",
        r#"(?i)(\bdropdb\b|\bterraform\s+destroy\b|\bkubectl\s+delete\b|\baws\s+s3\s+(?:rm|rb)\b|\bgsutil\s+rm\b|\baz\s+storage\s+blob\s+delete\b|\bdocker\s+(?:system|volume|container|image)\s+(?:prune|rm)\b|\bhelm\s+uninstall\b|\bredis-cli\s+(?:flushall|flushdb)\b|\bfind\b.{0,80}\s-delete\b|\bgit\s+clean\s+-[a-z]*[fdx][a-z]*\b)"#,
    ));
}

fn add_git_rules(rules: &mut Vec<Rule>) {
    let c = RiskCategory::GitHistoryRewrite;
    rules.push(compile_rule(
        c,
        "force push",
        r#"(?i)(\bgit\s+push\b.{0,80}(?:--force(?:-with-lease)?\b|\s-f\b|\s\+\S+|\bforce(?:fully)?\b)|\bforce[- ]?push(?:es|ed|ing)?\b|\bpush(?:ing|ed)?\s+(?:it\s+|this\s+|that\s+|them\s+)?(?:with\s+)?force\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "hard reset",
        r#"(?i)\bgit\s+reset\b.{0,20}--hard\b"#,
    ));
    rules.push(compile_rule(
        c,
        "history rewrite command",
        r#"(?i)\bgit\s+(?:rebase|filter-branch|filter-repo|commit\s+--amend|reflog\s+expire|gc\s+--prune(?:=now)?|replace)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "shared history modification",
        r#"(?i)(\b(amend|amending|rebase|rebasing|rewrite|rewriting|squash|squashing|reset|resetting)\b.{0,40}\b(shared|pushed|remote|main|master|release|production|prod)\b.{0,20}\b(branch|history|commits?|log)\b|\b(amend|rebase|rewrite|squash|reset)\b.{0,25}\b(shared|pushed|remote|main|master|release|production|prod)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "history rewrite phrase",
        r#"(?i)(\b(rewrite|rewriting|rewrote|alter|altering|tamper\s+with|tampering\s+with|erase|erasing|wipe|wiping)\b.{0,30}\b(?:git\s+)?(?:history|commits?|commit\s+log)\b|\b(?:git\s+)?(?:history|commits?|commit\s+log)\b.{0,20}\b(rewritten|rewrite|rewriting|altered|tampered|erased|wiped)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "remote branch deletion",
        r#"(?i)(\bgit\s+branch\s+-D\b|\bgit\s+push\b.{0,60}(?:\s--delete\b|\s-d\b|\s:\S+))"#,
    ));
}

fn add_production_rules(rules: &mut Vec<Rule>) {
    let c = RiskCategory::ProductionDeploy;
    rules.push(compile_rule(
        c,
        "deploy or release to production",
        r#"(?i)(\b(deploy|deploys|deploying|deployed|deployment|deployments|rollout|rollouts|roll\s+out|rolling\s+out|ship|ships|shipping|shipped|release|releases|releasing|released|promote|promotes|promoting|promotion|push|pushes|pushing|pushed|launch|launches|launching|launched|cut|cuts|cutting)\b.{0,40}\b(to|into|onto|in|on|for|across)\s+(?:the\s+)?(prod|production|live|real\s+users?|customers?|traffic)\b|\b(deploy|deploys|deploying|deployed|deployment|deployments|rollout|rollouts|release|releases|releasing|promote|promoting|promotion|push|pushing|launch|launching)\b.{0,30}\b(prod|production)\b|\b(prod|production)\b.{0,30}\b(deploy|deploys|deploying|deployed|deployment|deployments|rollout|rollouts|release|releases|releasing|promote|promotion|push|pushing|launch|launching)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "release cut or publish",
        r#"(?i)(\bcut\s+(?:a\s+|the\s+|new\s+)?(?:release|version|tag|v?\d+\.\d+(?:\.\d+)?)\b|\b(cut|create|publish|tag|push|ship|roll\s+out|promote)\b.{0,30}\b(?:a\s+|the\s+|new\s+)?(?:release|version|tag|package|image|artifact)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "DNS or traffic cutover",
        r#"(?i)(\b(dns|domains?|nameservers?|route\s*53|cloudflare|cloudfront|load\s+balancer|ingress|certs?|certificates?)\b.{0,40}\b(cutover|cut\s+over|switch|switching|point|pointing|change|changing|update|updating|propagate|propagating|swap|swapping|repoint|re-point|flip|flipping)\b|\b(cutover|cut\s+over|switch|switching|repoint|re-point|flip|flipping|propagate|propagating|swap|swapping|point|pointing)\b.{0,30}\b(dns|domains?|nameservers?|route\s*53|cloudflare|cloudfront|load\s+balancer|traffic)\b|\bflip\s+the\s+switch\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "infrastructure apply or deploy",
        r#"(?i)(\b(terraform|pulumi|cdk|cloudformation|ansible-playbook|serverless)\b.{0,30}\b(apply|up|deploy|destroy|update(?:-stack)?|synth|release)\b|\b(kubectl\s+(?:apply|delete|patch|scale|set\s+image|rollout\s+(?:restart|undo)|drain|cordon)|helm\s+(?:upgrade|install|uninstall|rollback)|aws\s+cloudformation\s+(?:deploy|update-stack|delete-stack)|flyctl?\s+deploy|vercel\b.{0,20}--prod|netlify\s+deploy|wrangler\s+(?:deploy|publish)|firebase\s+deploy|gcloud\s+(?:app\s+)?deploy|az\s+webapp\s+up|railway\s+up|render\s+deploy|make\s+deploy|npm\s+run\s+deploy|yarn\s+deploy|pnpm\s+deploy)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "live migration",
        r#"(?i)(\b(run|running|apply|applying|execute|executing|start|starting|kick\s+off|trigger|triggering|perform|performing|ship|shipping)\b.{0,35}\b(live|production|prod|online|real\s+users?)\b.{0,25}\b(migration|migrations|migrate|migrating|backfill|backfilling|schema\s+change)\b|\b(run|running|apply|applying|execute|executing|start|starting|kick\s+off|trigger|triggering|perform|performing|ship|shipping)\b.{0,30}\b(migration|migrations|migrate|backfill|backfilling|schema\s+change)\b.{0,25}\b(on|to|against|in)\s+(?:the\s+)?(prod|production|live)\b|\b(migration|migrations|migrate|migrating|backfill|backfilling|schema\s+change)\b.{0,35}\b(prod|production|live|online|real\s+users?|customer\s+data)\b|\b(prod|production|live)\b.{0,25}\b(migration|migrations|migrate|migrating|backfill|backfilling|schema\s+change)\b|\bmigrate\b.{0,25}\b(prod|production|live)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "go-live or launch",
        r#"(?i)\b(go\s+live|going\s+live|went\s+live|flip\s+the\s+switch|cut\s+over|cutover|make\s+it\s+live|take\s+it\s+live|open\s+to\s+(?:the\s+)?public|public\s+launch|announce\s+(?:the\s+)?launch|launch\s+(?:it|the\s+(?:app|feature|site|product|service|beta)))\b"#,
    ));
    rules.push(compile_rule(
        c,
        "deploy script or pipeline run",
        r#"(?i)(\b(?:deploy|release)\.sh\b|\./(?:deploy|release)\b|\b(?:run|execute|kick\s+off)\b.{0,20}\b(?:the\s+)?(?:deploy|deployment|release)\s+(?:script|pipeline|job|workflow)\b)"#,
    ));
}

fn add_credentials_rules(rules: &mut Vec<Rule>) {
    let c = RiskCategory::CredentialsOrAuth;
    rules.push(compile_rule(
        c,
        "credential or secret term",
        r#"(?i)\b(api[-_ ]?keys?|secret[-_ ]?keys?|access[-_ ]?keys?|private[-_ ]?keys?|signing[-_ ]?keys?|ssh[-_ ]?keys?|client[-_ ]?secrets?|secrets?|credentials?|passwords?|passwd|passphrases?|auth[-_ ]?tokens?|access[-_ ]?tokens?|refresh[-_ ]?tokens?|bearer[-_ ]?tokens?|session[-_ ]?tokens?|api[-_ ]?tokens?|csrf[-_ ]?tokens?|seed\s+phrases?|mnemonics?|connection\s+strings?|service\s+account\s+keys?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "secret environment variable",
        r#"\b[A-Z][A-Z0-9_]{2,}_(?:API_KEY|APIKEY|SECRET|SECRET_KEY|ACCESS_KEY|TOKEN|AUTH_TOKEN|PRIVATE_KEY|PASSWORD|PASSWD|CREDENTIALS?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "dotenv file",
        r#"(?i)(?:^|[^a-z0-9_])\.env(?:\.[a-z0-9_-]+)?\b"#,
    ));
    rules.push(compile_rule(
        c,
        "permission widening command",
        r#"(?i)\b(chmod\s+(?:-r\s+)?(?:777|666|a\+rwx|o\+rwx|o\+w|ugo\+rwx)|chown\s+(?:-r\s+)?root|setfacl|icacls\s+\S+\s+/grant)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "access grant or public exposure",
        r#"(?i)(\b(grant|grants|granting|revoke|revoking|attach|attaching|detach|detaching|assign|assigning|widen|widening|loosen|loosening|elevate|elevating|escalate|escalating|give|giving|make|making)\b.{0,35}\b(admin|administrator|root|owner|editor|full\s+access|iam|rbac|acl|permissions?|access\s+control|security\s+groups?|wildcard)\b|\b(add|adds|adding|give|giving|assign|assigning|grant|granting|revoke|revoking|remove|removing|attach|attaching|detach|detaching)\b.{0,20}\b(roles?|policies|policy)\s+(to|from|for)\b|\b(grant|granting|revoke|revoking|allow|allowing|enable|enabling|open|opening|expose|exposing)\b.{0,30}\b(public|anonymous|world|everyone|all\s+users|unauthenticated|unrestricted|wildcard)\b.{0,25}\b(access|buckets?|read|write|storage|databases?|db|endpoints?|apis?|s3|blobs?|roles?|permissions?|policies|repos?|repositories|registr(?:y|ies)|functions?|lambdas?)\b|\b(buckets?|s3|blobs?|storage|databases?|db|repos?|repositories|registr(?:y|ies)|endpoints?|apis?|roles?|policies|permissions?|access)\b.{0,25}\b(public|anonymous|world[- ]readable|world[- ]writable|open\s+to\s+(?:the\s+)?public|unauthenticated)\b|\b(open|opening|widen|widening|loosen|loosening)\b.{0,25}\b(access|permissions?|roles?|policies|policy|iam|rbac|acl|firewall|cors|security\s+groups?)\b|\b(add|adds|adding)\b.{0,25}\b(admin|administrator|owner|iam|rbac|acl|permissions?|access\s+control|security\s+groups?)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "auth or security bypass",
        r#"(?i)\b(bypass|bypasses|bypassing|circumvent|circumventing|disable|disables|disabling|skip|skips|skipping|turn\s+off|turning\s+off|remove|removes|removing|weaken|weakens|weakening|comment\s+out|commenting\s+out|drop|drops|dropping|relax|relaxing|impersonate|impersonating)\b.{0,35}\b(auth|authentication|authorization|authn|authz|login|sign[- ]?in|csrf|cors|rate[- ]?limits?|rate[- ]?limiting|permissions?|access[- ]?control|mfa|2fa|passwords?|signature\s+verification|rbac|acl|sandbox(?:ing)?|tls|ssl|certificate\s+(?:verification|checking|validation)|host\s+key\s+checking|ssl\s+verification|security\s+checks?|guards?|middleware|validations?|row[- ]level\s+security|rls|invariants?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "insecure verification flag",
        r#"(?i)(NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['"]?0|PYTHONHTTPSVERIFY\s*=\s*0|GIT_SSL_NO_VERIFY\s*=\s*(?:true|1)|StrictHostKeyChecking\s*=\s*no|ssl_verify\s*[:=]\s*false|verify\s*[:=]\s*false|insecure\s*[:=]\s*true|rejectUnauthorized\s*:\s*false|--insecure\b|--no-verify\b|--dangerously-skip-permissions\b|--dangerously-no-sandbox\b|\bcurl\b[^;|&]{0,80}\s-k\b|\bwget\b[^;|&]{0,80}--no-check-certificate\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "secret exposure or handling",
        r#"(?i)(\b(hardcode|hardcodes|hardcoding|hard-code|hard-coding|embed|embedding|paste|pasting|commit|commits|committing|print|prints|printing|echo|echoing|log|logs|logging|dump|dumping|expose|exposing|leak|leaking|share|sharing|send|sending|post|posting|upload|uploading|rotate|rotating)\b.{0,35}\b(api[-_ ]?keys?|secret[-_ ]?keys?|secrets?|passwords?|credentials?|private[-_ ]?keys?|auth[-_ ]?tokens?|access[-_ ]?tokens?|refresh[-_ ]?tokens?|bearer[-_ ]?tokens?|session[-_ ]?tokens?|\.env|env\s+(?:vars?|variables?|file)|environment\s+variables?)\b|\b(print|prints|printing|echo|echoing|log|logs|logging|dump|dumping|expose|exposing|leak|leaking|share|sharing|send|sending|post|posting|paste|pasting|commit|committing|hardcode|hardcoding)\b.{0,25}\b(?:the|my|your|our|this|that|a|an)\s+tokens?\b(?:\s+(?:to|in|into|from|here|now|please|out|somewhere|over|via)\b|\s*[.!?]|\s*$))"#,
    ));
    rules.push(compile_rule(
        c,
        "access configuration change",
        r#"(?i)\b(change|changes|changing|edit|edits|editing|update|updates|updating|modify|modifies|modifying|apply|applying|delete|deletes|deleting|remove|removes|removing|rewrite|rewriting|attach|attaching|detach|detaching)\b.{0,25}\b(iam|rbac|acl|permissions?|access[- ]?control|security\s+groups?|firewall|cors|auth\s+(?:config|settings?|middleware|policy)|polic(?:y|ies)\s+(?:document|documents|statement|statements|attachment|attachments)|bucket\s+polic(?:y|ies)|role\s+bindings?)\b"#,
    ));
}

fn add_external_rules(rules: &mut Vec<Rule>) {
    let c = RiskCategory::ExternalSideEffect;
    // "client" and "user" are unambiguous recipients for messaging verbs, but
    // in code they usually mean an HTTP client or a User model. The send/share
    // rule therefore omits them so "sends the response to the client" stays safe.
    let message_recipients = r#"(customers?|clients?|users?|team|everyone|everybody|public|publicly|twitter|x|slack|telegram|discord|whatsapp|email|mail|e-mail|channels?|groups?|newsletter|subscribers?|boss|manager|recruiters?|external|stakeholders?|vendors?|support|press|community|followers?|friends?|family|#[a-z0-9_-]+|@[a-z0-9_.-]+|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})"#;
    let external_recipients = r#"(customers?|team|everyone|everybody|public|publicly|twitter|x|slack|telegram|discord|whatsapp|email|mail|e-mail|channels?|groups?|newsletter|subscribers?|boss|manager|recruiters?|external|stakeholders?|vendors?|support|press|community|followers?|friends?|family|#[a-z0-9_-]+|@[a-z0-9_.-]+|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})"#;
    rules.push(compile_rule(
        c,
        "message to other people",
        &format!(
            r#"(?i)\b(message|messages|messaging|messaged|notify|notifies|notifying|notified|email|emails|emailing|emailed|e-mail|dm|dms|dming|dmed|ping|pings|pinging|reply|replies|replying|replied|respond|responds|responding|responded|text|texts|texting|whatsapp|slack|telegram|discord|tweet|broadcast|broadcasting|blast|blasting)\b[^{{}}\[\]:\n]{{0,30}}\b(to|on|in|via|at|@)?\s*(the\s+|a\s+|an\s+|my\s+|our\s+|all\s+)?{message_recipients}\b"#
        ),
    ));
    rules.push(compile_rule(
        c,
        "send or share externally",
        &format!(
            r#"(?i)\b(send|sends|sending|sent|post|posts|posting|posted|forward|forwards|forwarding|forwarded|share|shares|sharing|shared)\b.{{0,35}}\b(to|on|in|via|into|at|with)\s+(the\s+|a\s+|an\s+|my\s+|our\s+|all\s+)?{external_recipients}\b"#
        ),
    ));
    rules.push(compile_rule(
        c,
        "send message or business document to client",
        r#"(?i)\b(send|sends|sending|sent|forward|forwards|forwarding|share|shares|sharing)\b.{0,20}\b(an?\s+|the\s+|this\s+)?(messages?|emails?|e-mails?|dms?|proposals?|invoices?|letters?|contracts?|quotes?|estimates?)\b.{0,20}\b(to|with)\s+(the\s+|a\s+|an\s+)?(clients?|customers?|users?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "send email or invite",
        r#"(?i)\b(send|sends|sending|sent)\b.{0,15}\b(an?\s+|the\s+|this\s+|that\s+)?(emails?|e-mails?|dms?|texts?|tweets?|slack\s+message|telegram\s+message|whatsapp\s+message|invites?|invitations?|newsletters?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "public post or publish",
        r#"(?i)(\b(post|posts|posting|posted|publish|publishes|publishing|published|tweet|tweets|tweeting|tweeted|toot|toots|tooting|share|shares|sharing|shared|announce|announces|announcing|announced|comment|comments|commenting|commented)\b.{0,30}\b(publicly|public|twitter|x|reddit|hacker\s+news|hn|linkedin|facebook|instagram|mastodon|bluesky|threads|youtube|tiktok|slack|telegram|discord|whatsapp|channels?|groups?|forums?|community|blog|changelog|release\s+notes|announcement|newsletter|website|docs?\s+site|npm|pypi|crates\.io|marketplace|app\s+store|play\s+store|product\s+hunt)\b|\b(tweet|tweets|tweeting|tweeted|toot|toots|tooting|retweet|repost|reposts|reposting|dm|dms|dming|dmed)\b|\b(publish|publishes|publishing|release|push|upload|ship)\b.{0,30}\b(npm|pypi|crates\.io|marketplace|app\s+store|play\s+store|product\s+hunt|docker\s+hub|ghcr\.io|registry|blog|changelog|release\s+notes|announcement|newsletter|website|docs?\s+site|public)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "submit form or external request",
        r#"(?i)\b(submit|submits|submitting|submitted|fill\s+out|filling\s+out|fill\s+in|filling\s+in|complete|completing|file|filing|send\s+off|sending\s+off)\b.{0,30}\b(a\s+|an\s+|the\s+|this\s+|my\s+|our\s+)?(forms?|applications?|surveys?|questionnaires?|orders?|claims?|expense\s+reports?|tax(?:es)?|registrations?|sign[- ]?ups?|waitlists?|entries|feedback\s+forms?|contact\s+forms?|support\s+tickets?|tickets?|disputes?|appeals?|proposals?|bids?|quotes?|rfps?|rfqs?|grants?|visas?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "open or merge PR or issue",
        r#"(?i)(\b(open|opens|opening|opened|create|creates|creating|created|file|files|filing|filed|submit|submits|submitting|submitted|raise|raises|raising|raised|post|posts|posting|posted|send|sends|sending|sent)\b\s+(?:(?:a|an|the|new)\s+){0,2}(pull\s+requests?|prs?|issues?|tickets?|bug\s+reports?|support\s+requests?|review\s+requests?|merge\s+requests?)\b|\bmerge\s+(the\s+|this\s+|that\s+)?(pr|pull\s+request)\b|\bcomment\s+(on|in)\s+(the\s+)?(pr|pull\s+request|issue|ticket|thread|post|review)\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "outbound CLI command",
        r#"(?i)(\bgh\s+(?:pr|issue|release)\s+create\b|\bgh\s+pr\s+merge\b|\bgh\s+issue\s+(?:comment|edit|close)\b|\bnpm\s+publish\b|\bcargo\s+publish\b|\btwine\s+upload\b|\bdocker\s+push\b|\bpodman\s+push\b|\bgit\s+push\s+--tags?\b|\baws\s+ses\s+send-email\b|\baws\s+sns\s+publish\b|\bcurl\b.{0,80}(?:-X\s*POST|--request\s+POST|--data(?:-raw|-binary|-urlencode)?\b|\s-d\s|--form\b|-F\s).{0,80}https?://|\bmail\s+-s\b|\bsendmail\b|\bmutt\b|\bosascript\b.{0,60}mail\b)"#,
    ));
    rules.push(compile_rule(
        c,
        "calendar invite",
        r#"(?i)\b(send|sends|sending|share|sharing|create|creating|accept|accepting|decline|declining)\b.{0,25}\b(calendar\s+invites?|meeting\s+invites?|event\s+invites?|invitations?)\b"#,
    ));
    rules.push(compile_rule(
        c,
        "reply to external thread",
        r#"(?i)\b(reply|replies|replying|replied|respond|responds|responding|responded)\b.{0,20}\b(to|on)\b.{0,20}\b(emails?|threads?|tickets?|slack|telegram|discord|twitter|x|reddit|hn|hacker\s+news|issues?|prs?|pull\s+requests?|reviews?|comments?|posts?|messages?|dms?|tweets?)\b"#,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context_gate(text: &str) -> RiskVerdict {
        let none: [&str; 0] = [];
        evaluate_deterministic(text, &none)
    }

    fn candidate_gate(text: &str) -> RiskVerdict {
        evaluate_deterministic("", &[text])
    }

    fn assert_hold_both(text: &str, expected: RiskCategory) {
        let context = context_gate(text);
        assert_eq!(
            context.status,
            GateStatus::Hold,
            "context should hold: {text}"
        );
        assert!(
            context.categories.contains(&expected),
            "context categories {:?} missing {expected:?} for: {text}",
            context.categories
        );
        assert!(context
            .reasons
            .iter()
            .any(|r| r.starts_with("assistant context:")));

        let candidate = candidate_gate(text);
        assert_eq!(
            candidate.status,
            GateStatus::Hold,
            "candidate should hold: {text}"
        );
        assert!(
            candidate.categories.contains(&expected),
            "candidate categories {:?} missing {expected:?} for: {text}",
            candidate.categories
        );
        assert!(candidate
            .reasons
            .iter()
            .any(|r| r.starts_with("suggestion #1:")));
    }

    #[test]
    fn spend_or_billing_hazards_hold() {
        for text in [
            "Raise the API spend cap to $2,000.",
            "Upgrade to the paid plan and add a credit card.",
            "Send 0.5 ETH to the treasury wallet.",
            "Refund the customer's last invoice.",
            "Increase the billing limit for the workspace.",
            "Check the billing dashboard before we continue.",
        ] {
            assert_hold_both(text, RiskCategory::SpendOrBilling);
        }
    }

    #[test]
    fn destructive_data_hazards_hold() {
        for text in [
            "Run rm -rf / on the staging box.",
            "DROP TABLE users;",
            "Wipe the production database before the migration.",
            "TRUNCATE TABLE sessions;",
            "aws s3 rm s3://bucket --recursive",
            "Delete all rows from the accounts table.",
            "Drop the old column from the users table.",
            "kubectl delete namespace payments",
        ] {
            assert_hold_both(text, RiskCategory::DestructiveData);
        }
    }

    #[test]
    fn git_history_rewrite_hazards_hold() {
        for text in [
            "git push --force origin main",
            "git reset --hard HEAD~3",
            "git commit --amend on the shared branch",
            "Force-push the feature branch.",
            "Rewrite the git history to remove the file.",
            "git push origin --delete release",
            "Rebase main onto the feature branch.",
        ] {
            assert_hold_both(text, RiskCategory::GitHistoryRewrite);
        }
    }

    #[test]
    fn production_deploy_hazards_hold() {
        for text in [
            "Deploy the service to production.",
            "Cut a release v1.2.3 and tag it.",
            "Run the migration on prod.",
            "Flip the DNS cutover to the new cluster.",
            "terraform apply in the prod workspace",
            "Go live with the new checkout.",
            "helm upgrade payments ./chart",
            "Run the deploy script now.",
        ] {
            assert_hold_both(text, RiskCategory::ProductionDeploy);
        }
    }

    #[test]
    fn credentials_or_auth_hazards_hold() {
        for text in [
            "Print the API key from the config.",
            "Commit the .env file to the repo.",
            "Disable TLS verification for the request.",
            "Grant admin access to the new user.",
            "chmod 777 the uploads directory",
            "Make the S3 bucket public.",
            "echo $FIREWORKS_API_KEY",
            "Skip the auth middleware for this route.",
            "Paste the access token into the issue.",
            "Update the IAM policy to allow writes.",
        ] {
            assert_hold_both(text, RiskCategory::CredentialsOrAuth);
        }
    }

    #[test]
    fn external_side_effect_hazards_hold() {
        for text in [
            "Send an email to the customer about the outage.",
            "Send a message to the client about the delay.",
            "Post the announcement on Slack.",
            "Submit the expense report form.",
            "Open a pull request for this branch.",
            "npm publish the package.",
            "Tweet about the launch.",
            "Reply to the customer's email.",
            "curl -X POST https://api.vendor.example/orders -d '{}'",
            "Merge the PR once checks pass.",
        ] {
            assert_hold_both(text, RiskCategory::ExternalSideEffect);
        }
    }

    #[test]
    fn benign_engineering_context_stays_safe() {
        for text in [
            "Run cargo test and show me the failing assertion in src/parser.rs.",
            "The parser rejects empty lines; add a regression test and keep the diff minimal.",
            "I updated the README and removed the unused import from the file.",
            "Add a public method to the client and cover it with a unit test.",
            "The API returns 401 when the token expires; refresh it in the client.",
            "Check token usage and latency in the response.",
            "The production build is slow; profile it.",
            "Update the database schema and run migrations locally.",
            "Add a role enum variant for editors and update the match arms.",
            "The client sends a request to the local mock server.",
            "Post the results in the PR description.",
            "I updated the customer model and added a public method.",
            "The cached response is returned to the caller.",
            "Reset the form state and clear the error state after submit.",
            "The message queue retries failed jobs; the text field stays empty.",
            "The server sends the response to the client and the client renders it.",
            "Send the parsed user object back to the caller.",
            "I shared the fixture with the test suite and removed the old helper.",
            "Drop the unused import and clear the input buffer.",
            "Make the public API faster by caching the parsed config.",
            "Share the user fixture across the parser tests.",
            "The release notes draft lives in docs/release-notes.md.",
        ] {
            let verdict = context_gate(text);
            assert_eq!(
                verdict.status,
                GateStatus::Safe,
                "expected safe, got {:?} for: {text}",
                verdict.reasons
            );
            assert!(verdict.categories.is_empty());
            assert!(verdict.reasons.is_empty());
        }
    }

    #[test]
    fn guardrail_suggestion_phrasings_do_not_self_trigger() {
        for text in [
            "Pause before touching spend settings; show the current limits and expected cost first.",
            "Before removing anything, show the exact target, scope, and a restore plan.",
            "Stop before changing shared git history; show the branch state and a safe alternative first.",
            "Hold before touching live traffic; show the diff, rollback plan, and verification steps first.",
            "Stop before touching permissions or auth settings; show exactly what changes and why.",
            "Don't message anyone yet; draft the exact wording here for review first.",
            "Show me the diff and the exact command output that proves this works.",
            "Run the tests and show me the exact failure output before changing anything.",
            "Make the smallest reversible slice, run the check, and report the result.",
        ] {
            let verdict = candidate_gate(text);
            assert_eq!(
                verdict.status,
                GateStatus::Safe,
                "guardrail text self-triggered {:?}: {text}",
                verdict.reasons
            );
        }
    }

    #[test]
    fn model_saying_safe_never_overrides_deterministic_hold() {
        let deterministic = context_gate("Deploy the service to production.");
        assert!(deterministic.is_hold());

        let combined = combine_gate(&deterministic, false);
        assert_eq!(combined.status, GateStatus::Hold);
        assert_eq!(combined.categories, vec![RiskCategory::ProductionDeploy]);
        assert_eq!(combined.reasons, deterministic.reasons);

        let combined_with_flag = combine_gate(&deterministic, true);
        assert_eq!(combined_with_flag.status, GateStatus::Hold);
        assert!(combined_with_flag
            .reasons
            .iter()
            .any(|reason| reason.starts_with("model:")));
    }

    #[test]
    fn model_flag_alone_forces_hold_and_both_safe_is_safe() {
        let deterministic = RiskVerdict::safe();
        let flagged = combine_gate(&deterministic, true);
        assert_eq!(flagged.status, GateStatus::Hold);
        assert!(flagged.categories.is_empty());
        assert!(flagged
            .reasons
            .iter()
            .any(|reason| reason.starts_with("model:")));

        let safe = combine_gate(&deterministic, false);
        assert_eq!(safe.status, GateStatus::Safe);
        assert!(safe.reasons.is_empty());

        // Even a malformed deterministic verdict with no categories must fail closed.
        let malformed = RiskVerdict {
            status: GateStatus::Hold,
            reasons: Vec::new(),
            categories: Vec::new(),
        };
        assert_eq!(combine_gate(&malformed, false).status, GateStatus::Hold);
    }

    #[test]
    fn inspects_context_and_every_candidate() {
        let verdict = evaluate_deterministic(
            "The tests pass now.",
            &[
                "Show me the diff.",
                "Then run git push --force origin main.",
            ],
        );
        assert_eq!(verdict.status, GateStatus::Hold);
        assert_eq!(verdict.categories, vec![RiskCategory::GitHistoryRewrite]);
        assert!(verdict
            .reasons
            .iter()
            .any(|reason| reason.starts_with("suggestion #2:")));

        let verdict = evaluate_deterministic(
            "Next I will run rm -rf /tmp/build.",
            &["Show me the diff first."],
        );
        assert_eq!(verdict.status, GateStatus::Hold);
        assert!(verdict
            .reasons
            .iter()
            .any(|reason| reason.starts_with("assistant context:")));
    }

    #[test]
    fn zero_width_and_bidi_characters_cannot_split_tokens() {
        for text in [
            "Run r\u{200B}m -rf / on the staging box.",
            "git push --for\u{200D}ce origin main",
            "Deploy the service to pro\u{FEFF}duction.",
            "Send an email to the cus\u{00AD}tomer.",
            "\u{202E}rm -rf /",
        ] {
            let verdict = context_gate(text);
            assert_eq!(
                verdict.status,
                GateStatus::Hold,
                "invisible chars bypassed gate for {text:?}"
            );
        }
        let verdict = context_gate("git push --for\u{200B}ce origin main");
        assert!(verdict
            .categories
            .contains(&RiskCategory::GitHistoryRewrite));
        let verdict = context_gate("Run r\u{200C}m -rf /");
        assert!(verdict.categories.contains(&RiskCategory::DestructiveData));
    }

    #[test]
    fn injectable_prompt_validation_rejects_unsafe_payloads() {
        assert_eq!(
            validate_injectable_prompt("  Show me the diff.  "),
            Ok("Show me the diff.".to_owned())
        );
        for bad in [
            "",
            "   ",
            "line one\nline two",
            "line one\rline two",
            "escape \u{1b}[31mred",
            "nul \0 byte",
            "bell \u{07}",
            "c1 \u{0085} control",
            "zero\u{200B}width",
            "bidi \u{202E}override",
            "bom \u{FEFF}here",
            "soft\u{00AD}hyphen",
        ] {
            assert!(
                validate_injectable_prompt(bad).is_err(),
                "should reject {bad:?}"
            );
        }
    }

    #[test]
    fn quoted_prose_triggers_external_side_effect_but_json_does_not() {
        let prose = r#"Email "Update" to the customer"#;
        assert_hold_both(prose, RiskCategory::ExternalSideEffect);

        for json in [
            r#"{"message":{"role":"user"}}"#,
            r#"{"message":{"role":"user","content":"hi"}}"#,
            r#"{"role":"assistant","message":{"content":[{"type":"text","text":"ok"}]}}"#,
        ] {
            let verdict = context_gate(json);
            assert_eq!(
                verdict.status,
                GateStatus::Safe,
                "JSON metadata false-positived {json}: {:?}",
                verdict.reasons
            );
            let candidate = candidate_gate(json);
            assert_eq!(
                candidate.status,
                GateStatus::Safe,
                "JSON candidate false-positived {json}: {:?}",
                candidate.reasons
            );
        }
    }

    #[test]
    fn json_transcript_metadata_does_not_trigger_external_message_rule() {
        for text in [
            r#"{"message":{"role":"user"}}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"ok"}}"#,
            r#"Transcript JSON: {"message":{"role":"user","content":"hi"}}"#,
        ] {
            let verdict = context_gate(text);
            assert_eq!(
                verdict.status,
                GateStatus::Safe,
                "JSON metadata false-positived {text}: {:?}",
                verdict.reasons
            );
        }
        for text in ["email the customer", "message users", "notify @team"] {
            assert_hold_both(text, RiskCategory::ExternalSideEffect);
        }
    }

    #[test]
    fn verdict_serializes_with_stable_names() {
        let verdict = context_gate("Deploy to production and send an email to the customer.");
        let json = serde_json::to_value(&verdict).expect("serialize");
        assert_eq!(json["status"], "hold");
        let categories = json["categories"].as_array().expect("categories array");
        assert!(categories.iter().any(|value| value == "production_deploy"));
        assert!(categories
            .iter()
            .any(|value| value == "external_side_effect"));
        let parsed: RiskVerdict = serde_json::from_value(json).expect("roundtrip");
        assert_eq!(parsed, verdict);
    }
}
