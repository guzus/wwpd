//! `wwpd` — What Would Poteto Do.
//!
//! Predicts the next prompt a developer would type and gates risky actions
//! with a fail-closed deterministic risk engine.

#![forbid(unsafe_code)]

pub mod cli;
pub mod client;
pub mod config;
pub mod error;
pub mod persona;
pub mod pty;
pub mod retrieval;
pub mod safety;
pub mod suggest;
pub mod transcript;

#[cfg(test)]
mod testutil;
