#![forbid(unsafe_code)]

//! Color-typed RVSDG optimization, 6-ISA 8-word vocabulary basis selection,
//! symplectic phase-space rooms, vacuum-cone Pareto search, and oracle certs.
//!
//! All metrics live in the strict minimization cube `Z>=0^8` (lower is
//! strictly better on every color axis).

pub mod agx_tile;
pub mod basin16;
pub mod color_type;
pub mod color_waist_pass;
pub mod isa_words;
pub mod oracle_cert;
pub mod room_exec;
pub mod symplectic_room;
pub mod vacuum_search;

pub use self::agx_tile::*;
pub use self::basin16::*;
pub use self::color_type::*;
pub use self::color_waist_pass::*;
pub use self::isa_words::*;
pub use self::oracle_cert::*;
pub use self::room_exec::*;
pub use self::symplectic_room::*;
pub use self::vacuum_search::*;
