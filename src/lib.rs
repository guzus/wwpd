//! `wwpd` — What Would Poteto Do.
//!
//! Predicts the next prompt a developer would type and gates risky actions
//! with a fail-closed deterministic risk engine.

#![forbid(unsafe_code)]

pub mod bench;
pub mod cli;
pub mod client;
pub mod config;
pub mod corpus;
pub mod demo;
pub mod error;
pub mod feed;
pub mod fixtures;
pub mod fleet;
pub mod output;
pub mod persona;
pub mod pty;
pub mod retrieval;
pub mod run;
pub mod safety;
pub mod suggest;
pub mod transcript;
pub mod watch;

#[cfg(test)]
mod testutil;
