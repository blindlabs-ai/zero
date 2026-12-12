#![forbid(unsafe_code)]

//! Unified `zero` proof-carrying compiler, sovereign TCB verifier, Z3 `QF_BV`
//! translation validation oracle, static crate auditor, and CLI driver.

pub mod asm;
pub mod audit;
pub mod cli;
pub mod fe;
pub mod ir;
pub mod monoid;
pub mod opt;
pub mod tcb;
pub mod tv;

#[doc(hidden)]
pub use crate::tv::{smt2, x86_decode};
