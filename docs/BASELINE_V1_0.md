# Wave 4 v1.0 Frozen Baseline Manifest (`T_0`)

This manifest freezes the exact Wave 4 v1.0 state of the repository before any Wave 5 edits begin.

## 1. Training Set Disqualification (`T_0`)

The following artifacts and repositories constitute **Training Set `T_0`** and are **permanently disqualified as Out-Of-Sample (OOS) validation evidence** for Wave 5 and beyond:

- `zero` (all 8 workspace crates: `zero-ir`, `zero-tcb`, `zero-fe`, `zero-opt`, `zero-asm`, `zero-tv`, `zero-audit`, `zero-cli`)
- `zero-check`
- `zero-cc`
- `wtx` (including its Cargo dependency DAG)
- The 8 Wave 4 benchmark kernels: `backward_deque_idx`, `byte_cmp_ct`, `idct8_1d_combine`, `rans_refill_branchless`, `zcc_paeth_pred8`, `zcc_zigzag_u8_8`, `wtx_mask_xor8_u32`, `cyclic_slice_acc`

All Wave 5 generalization claims must be evaluated against strictly unseen holdout crates and a parameterized translation-validation fuzz seed (`--fuzz-tv --seed <u64|0xhex> --count <N>`) executed only at Gate 5.

## 2. Exact Wave 4 v1.0 Metrics

### 2.1 Workspace Test Suite and Codebase Size

- **Workspace Tests**: `91/91` passing (`RUSTFLAGS="-D warnings"`, `0` warnings, `rustfmt --edition 2024 --check` clean)
  - `crates/zero-ir`: `18/18` (`6,969` source LOC, `112` test LOC, `7,081` total LOC)
  - `crates/zero-tcb`: `16/16` (`3,884` source LOC, `4,120` test LOC, `8,004` total LOC)
  - `crates/zero-fe`: `6/6` (`5,009` source LOC, `797` test LOC, `5,806` total LOC)
  - `crates/zero-opt`: `13/13` (`9,162` source LOC, `1,795` test LOC, `10,957` total LOC)
  - `crates/zero-asm`: `9/9` (`10,483` source LOC, `1,529` test LOC, `12,012` total LOC)
  - `crates/zero-tv`: `10/10` (`6,693` source LOC, `1,263` test LOC, `7,956` total LOC)
  - `crates/zero-audit`: `5/5` (`6,696` source LOC, `362` test LOC, `7,058` total LOC)
  - `crates/zero-cli`: `14/14` (`1,722` source LOC, `1,774` test LOC, `3,496` total LOC)
- **Total Workspace LOC**: `50,618` source LOC (`83` `.rs` files under `crates/*/src/`), `11,752` test LOC, `62,370` total LOC.

### 2.2 Lean 4.36.0 + `lean4checker` Formal Proofs

- **Total Public Theorems**: `71` (`0` `sorry`, `axiom`, `admit`, `native_decide`, `ofReduceBool`, or `ofReduceNat`)
  - `lean/ZeroAxioms.lean`: `55` public theorems (`58` total `theorem` decls, `1,141` lines), SHA-256 `76887a97ee534ef52afc76a86a7d40c240eec46abc99146468335f2219ec91fb`
  - `lean/ZeroTcbSpec.lean`: `16` public theorems (`27` total `theorem` decls, `1,529` lines), SHA-256 `4604e55825d8803f76b0e5b05e1545fdad80e8357a53e41faf75ccdb868793b1`

### 2.3 Z3 4.15.1 `QF_BV` Real-Byte Translation Validation (`zero-tv`)

- `rans_refill_branchless`: `ProvenEquivalent` (`UNSAT`), `46` bytes, `14` insns, `0` unrolls, `15 ms` Z3, `has_c4=false`
- `byte_cmp_ct`: `ProvenEquivalent` (`UNSAT`), `31` bytes, `7` insns, `0` unrolls, `71 ms` Z3, `has_c4=true`
- `zcc_zigzag_u8_8`: `ProvenEquivalent` (`UNSAT`), `52` bytes, `11` insns, `0` unrolls, `72 ms` Z3, `has_c4=true`
- `zcc_paeth_pred8`: `ProvenEquivalent` (`UNSAT`), `86` bytes, `18` insns, `0` unrolls, `1,293 ms` Z3, `has_c4=true`
- `REX.R` bit-flip knockout (`rans_refill_branchless` offset `16`): `Counterexample` (`SAT`, `5,353`-byte Z3 model, `41 ms`)
- `VEX.R` bit-flip knockout (`zcc_paeth_pred8` offset `0`): `Counterexample` (`SAT`, `35,753`-byte Z3 model, `560 ms`)

### 2.4 Measured Release Benchmarks (`AMD Ryzen 9 3900X`, Zen 2, `rustc 1.91.0`)

All 8 Wave 4 kernels measured via `env -u RUSTFLAGS cargo test -p zero-cli --test live_bench --release -- --nocapture` (`0` spills, `BIT-EXACT` parity):

| Kernel | rustc 1-call (ns) | zero 1-call (ns) | 1-call Speedup | rustc 16K (ns) | zero 16K (ns) | 16K Speedup | TCB (ms) | Insns | 0xC4 VEX | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `backward_deque_idx` | 7.696 | 2.829 | 2.72x | 8.992 | 2.978 | 3.02x | 0.406 | 34 | YES | BIT-EXACT |
| `byte_cmp_ct` | 1.183 | 1.489 | 0.79x | 1.584 | 1.738 | 0.91x | 0.697 | 7 | YES | BIT-EXACT |
| `idct8_1d_combine` | 8.198 | 2.812 | 2.92x | 8.592 | 2.872 | 2.99x | 9.475 | 30 | YES | BIT-EXACT |
| `rans_refill_branchless` | 0.467 | 1.760 | 0.27x | 1.234 | 1.777 | 0.69x | 0.091 | 14 | NO | BIT-EXACT |
| `zcc_paeth_pred8` | 2.129 | 1.740 | 1.22x | 2.168 | 2.053 | 1.06x | 5.667 | 18 | YES | BIT-EXACT |
| `zcc_zigzag_u8_8` | 1.645 | 1.736 | 0.95x | 1.745 | 1.797 | 0.97x | 0.423 | 11 | YES | BIT-EXACT |
| `wtx_mask_xor8_u32` | 1.495 | 1.526 | 0.98x | 1.518 | 1.787 | 0.85x | 0.381 | 7 | YES | BIT-EXACT |
| `cyclic_slice_acc` | 3.183 | 5.232 | 0.61x | 2.970 | 5.096 | 0.58x | 1.768 | 45 | NO | BIT-EXACT |

### 2.5 Audit Tier Distribution and `tcb_compiled` Split

- `wtx` DAG (`--deps --audit-external`, `201` crates, `50,317` functions): `93` `tcb_compiled`, `12,830` `static_prover`, `907` `async_mealy`, `35,997` `host_shell`, `490` `censored`, `0` spills, `15` safety errs, `M_obs = 990` permille (`tcb_compiled / (tcb_compiled + static_prover) = 93 / 12,923 = 0.72%`).
- `zero/crates` (`--catalyze`, `83` files, `1,097` functions): `11` `tcb_compiled`, `639` `static_prover`, `0` `async_mealy`, `442` `host_shell`, `5` `censored`, `0` spills, `0` safety errs, `M_obs = 996` permille (`tcb_compiled / (tcb_compiled + static_prover) = 11 / 650 = 1.69%`).
- `zero-check/src` (`19` files, `982` functions): `45` `tcb_compiled`, `598` `static_prover`, `0` `async_mealy`, `332` `host_shell`, `7` `censored`, `M_obs = 997` permille.
- `zero-cc/src` (`22` files, `1,122` functions): `37` `tcb_compiled`, `567` `static_prover`, `0` `async_mealy`, `498` `host_shell`, `20` `censored`, `M_obs = 987` permille.
- `wtx/wtx` (`726` files, `4,952` functions): `28` `tcb_compiled`, `700` `static_prover`, `476` `async_mealy`, `3,736` `host_shell`, `12` `censored`, `M_obs = 995` permille.

## 3. Frozen File SHA-256 Digests (83 Rust Source Files + 2 Lean Files = 85 Total)

```text
08ce115ed3fb0642579d5a0d4a6fdf2a8d945090becb7a0213ed7f5c4bf67035  crates/zero-asm/src/aarch64/mod.rs
4a2ca96df8e4497ae058fd5f4231ba46c9631ef9ef43b63a6d88064868d5ae75  crates/zero-asm/src/aarch64/ops.rs
b2dababfc98f7bad4f948e72558f9262dc4e64060e43260444709cbacc56bfe0  crates/zero-asm/src/elf64.rs
192d4a346c5e16c313219c920915fb62071454e73a45d1c4692368ca5af441ef  crates/zero-asm/src/isle/lower.rs
799a35a48b5ecf703b4779597671bfe6c77371d5b3993adb01d6ee9897301fc6  crates/zero-asm/src/isle/lower_regions.rs
6a6619fd8a331ce091e008249950f9237314b8576ead7e72cd18b6ced4cc4f88  crates/zero-asm/src/isle/mod.rs
89a4091f20eabc4c5fe64cefa8625dd3cbe978b5fcae9af1089ded96b092f05d  crates/zero-asm/src/isle/patterns.rs
a9be5674f4fb50bcb2603dbd422ec02232c3eb351df9da3f0945682caa0ad65a  crates/zero-asm/src/isle/regalloc.rs
76f833c8c8cf09d2deb963c7124cc057ad004b06716186251a07cb1fa9fe0b90  crates/zero-asm/src/isle/simd.rs
430804285b303d97adb4686b373b226f2dd30567bdd07fe2df1c90deee0a47d5  crates/zero-asm/src/isle/simd_match.rs
338944ab715c03ae691c3fa418ba0561aac154f8155c778fa02c98ea6aa222e1  crates/zero-asm/src/lib.rs
1ec0e97d00e157cdfa6e95f48ee792d9d324d047138af516eb0b7aa7d5982ad7  crates/zero-asm/src/wasm32.rs
4207de74dbeba47094a342ca764e656d560d89e1249ecfb7d1623a82e1c9ad62  crates/zero-asm/src/x86_64/encode.rs
f72ba82a0865da7f221532139eb0b5fd3c5b0acd83b85b17d2a8029fe8584337  crates/zero-asm/src/x86_64/exec.rs
5e9684594b8d0348329c8bec85b43f0cbbbac08b99f4b227f9476a562e824e91  crates/zero-asm/src/x86_64/mod.rs
452446e85e9df745a9907f5227d449533ea901efa47637ed454ce1ef7c068dea  crates/zero-asm/src/x86_64/scalar.rs
9c17cac40c017a987d6a7c8495defd6fb20a1b21571a84705d411c3a0489a119  crates/zero-asm/src/x86_64/scalar_ops.rs
15364f9aa65733c301f8999a19b3f50e5345d028d45372fe1741c5a5a07adae8  crates/zero-asm/src/x86_64/simd.rs
22d80abf14ee7d795187ae827525af65abb52d3d18a5e203b3c48c1bf5d3b49e  crates/zero-audit/src/catalyze/mod.rs
3c08f07dbb78fc58cf4820fa15e25647656585d8401349d664298e85a7ce0723  crates/zero-audit/src/catalyze/prover.rs
6640a8cd1fa58e6116d865d86898a698439c45cd59fb72bd3ae43c6fe6f50b2c  crates/zero-audit/src/catalyze/report.rs
eef7d6c51fdea44523dd759670472a4299ddcf3e973f853bc9fbb30a5aefe798  crates/zero-audit/src/catalyze/shift_prover.rs
4db9fd2debf6998d1d4ed0d461fca3d57a27cef5e07ab92a7138c4f9ebcd7c5c  crates/zero-audit/src/dep_graph/manifest.rs
d99e75efbd23408b4feed916d426090dd86fccd05b23a1ce0ef832f5aea265d1  crates/zero-audit/src/dep_graph/mod.rs
7f87390a888e4ced4ece314372786e4e0a5a8128146e1163086db831e8733dc5  crates/zero-audit/src/lib.rs
cb8f9553d1f686c4ecaad2aa0c1706e52be3f87ed77487186e1bee62d47b9c00  crates/zero-audit/src/lint/mod.rs
40010ea8c06d33007e206f94bf862fc672c183df0d553586df172a6afac83ec2  crates/zero-audit/src/lint/perf.rs
ecbdad1c8690eb8a7542738795d887a890fe5508ad3fb2ec5472cf2bd3da1381  crates/zero-audit/src/poll_mealy.rs
73560e61afdb8a2cbbb044ed0cf36d2b549210e74afdca35e892bd9db987f844  crates/zero-audit/src/scanner.rs
126d08098283fca047f7e7f6e8d2642a8b4f05b8dc97fcff2b65bf242f842e5d  crates/zero-audit/src/tissue.rs
989c3ca882f778076edfde1e45706524f2275e7fcf71187ab1b2fc9ae3fee8af  crates/zero-cli/src/audit_fmt.rs
028eacd09c7a30e644e70e094e61ace0e66d7dd59ef4e2150be573170e0111ec  crates/zero-cli/src/bench_kernels.rs
e03583f70ca5f6387aca136a7c57bcc8ca6b5c995abe0fdc573bcbb650fcb55f  crates/zero-cli/src/lib.rs
75d44a81229dac435988b55c0d02871c230f2ef1ba6eb84587ade7deae9f08f3  crates/zero-cli/src/main.rs
bbf5dfe81e0909078c2857a3ebaa4c82d736113f902f2ceb7f8b51608e235b58  crates/zero-fe/src/kernel_fe/lexer.rs
4cfea44bd5ec3d0aa17d410da84251a3f23da84f1971762dc320a145b530823b  crates/zero-fe/src/kernel_fe/mod.rs
6314d319cc6374f9790447490a53aa0319444916b19cd03f908bbf5f988d3326  crates/zero-fe/src/lib.rs
227f43043ac609daa04e44c74cf98c1e63fdf0fe5516808d487925f1cfc9f288  crates/zero-fe/src/mir_bridge/cfg.rs
294c7fddc7452f8c12b8778ccea476bc306d47233a03b7de9d220d06e18022a5  crates/zero-fe/src/mir_bridge/lower/eval.rs
96c83d498930eb121dd41d4037061f1b6e2e073acdc74ebff30c020db8d79806  crates/zero-fe/src/mir_bridge/lower/loops.rs
5423d30ff2f12946fd179bf82967aa5ea07c82d4545456ccb1b35460f41b4102  crates/zero-fe/src/mir_bridge/lower/mod.rs
19776d4b2e314dfa260041f59237b5c5c2a5aec205f97d3994bf7ec47fd66437  crates/zero-fe/src/mir_bridge/mod.rs
d7cac1249bd6bd9a8d0ecc18084673659b59b62105f7f7a5948a68f3be57aa7d  crates/zero-fe/src/mir_bridge/parse.rs
52c399c6e56c3f15d4a1f1b6cd039e05dd4991d7f22862109aacbb78f78de1f4  crates/zero-ir/src/lattice/domain.rs
5a4c61c024d5235178a3fd040196691010f26ffbc48d8ba801f3db62934dfc52  crates/zero-ir/src/lattice/eval.rs
587f5885cb1fb3a055a62da6e98b852eb709cb5c2ecbcdbaf1fa5dc99e9a3746  crates/zero-ir/src/lattice/mod.rs
e2cbde816a653e53baeffdcb7fb76d5772d564e250dede8b8fcec1f8a84ba7af  crates/zero-ir/src/lib.rs
164a3b80ab4a8edaa0be807a915b168c7ec101ae828c1de275d80fd6e6b711be  crates/zero-ir/src/packed_dbm/alias.rs
aafc7534dff2a683d785c2f0c4cc1c0c79e48dd62c00b1e45c473b7a32b694d8  crates/zero-ir/src/packed_dbm/mod.rs
8378ff02fcd6658342838f4388b5beccfeb25af461eb442ef0b21aefa4c2f502  crates/zero-ir/src/rvsdg/eval.rs
85e1b4c731b0411dd2bea3e752004ae631d5e870c2332cb25ae054e4ecde4631  crates/zero-ir/src/rvsdg/mod.rs
549ed7fdb01db2ff191fc129fd0da720a5d8a880fa99b313f02e226996d0f9af  crates/zero-ir/src/util.rs
7d33c139dba5fbd67995e11b9e4c5c1d03fd753263b1cb885bc991f170461c05  crates/zero-ir/src/witness.rs
1faeb1d3a33b1d3738071b02d6b442f527e138f28cca5c3773e68763ee0de2a7  crates/zero-opt/src/aegraph/cleanup.rs
31e605357029fa340f5279feff473a927c9faaa759a94117d16270d1b662d8f1  crates/zero-opt/src/aegraph/egraph.rs
b8b7ad168f725c351714c9d5f7425b053fd83fd2489f31652fff252f7385d93a  crates/zero-opt/src/aegraph/extract.rs
15369a6a3f9728be539c1a28fb0bd8c8ce33ab51efda7dfc3a3a9dfc349cca45  crates/zero-opt/src/aegraph/mod.rs
6cc329bce74161735c2394ba88c991d38d5e4eeffecc1a6dcaacdb4f54f0b2a8  crates/zero-opt/src/aegraph/rules/arith.rs
1ae69ed94d084ddeb8307ed9cfbd499f08067d0fc8f3b3477dc766997072626e  crates/zero-opt/src/aegraph/rules/mod.rs
43bdaccd1e2eaaf9447d19eea411b397aef7c843f38af7a3a33ec723bb3654c4  crates/zero-opt/src/chordal_ra.rs
6dfbdf5b1a80b09c4ec7999a9d1650e26e732e4cfc8839e695c6d569d9559eaa  crates/zero-opt/src/fixpoint/mod.rs
9f310fd491e9c2b34c8c5e6c3cb8de05fd6ce768f423e57f0320322b5e55b8a2  crates/zero-opt/src/fixpoint/widen.rs
4e4498f4890f23468ba35fdea9a2c0dc884672b2aede4dc0748e944b5e7b52f5  crates/zero-opt/src/lib.rs
f747fab79e90f5573647397684270f2a861880427f4c699d7a2e4821e95ed868  crates/zero-opt/src/poc_synth.rs
3899b958907096009e5edaf18fda58e654449b00fc58412094173d2ce9f83a12  crates/zero-opt/src/unroll/clone.rs
a83d2d34aa2ecad8c650228665f18cd862c20293c530ad859600884c94bbc719  crates/zero-opt/src/unroll/mod.rs
9e1ac08e435af9108a84973f0620ffd8b162ec50b07d61e20018ff5f3245d948  crates/zero-tcb/src/check_lowering/binary.rs
ff4aa255ffa9213188d6979467b76f824466e9672d593aa67e5b84f6fec74626  crates/zero-tcb/src/check_lowering/def_init.rs
8f7841d3128e13e910d43f3658efddd1cdd66c0252bcaf852b66223ac3d42eda  crates/zero-tcb/src/check_lowering/mod.rs
554eef0e8ca7e16b963e647882ca796dc8a9c0013656102fb1ed0efafaa288b6  crates/zero-tcb/src/check_lowering/reg_alloc.rs
6669c44a4066f918073df39356d4b8910c42776cd2abe42de674f21095ca7a8c  crates/zero-tcb/src/check_rewrites/conditions.rs
549fedbfe24270b027f43362f31a94d1a4bb18a60b27f10b8b5d33f7f47e1f15  crates/zero-tcb/src/check_rewrites/mod.rs
b5401d30e8f570ea3f74d408088ceaee0f5bd3533a79c000d41ad6c7a5e1066a  crates/zero-tcb/src/check_safety.rs
93436cd087f585d6ab36715860cfdd650b673c27e5a7ac3cdccf79d1f8244c30  crates/zero-tcb/src/lib.rs
e02bdd9f9ae5b63d12a192ccf45e22af444e1a1718a2f2d979b17c8f38539563  crates/zero-tv/src/lib.rs
469d1f1b0c58fc576d43f47ab145f2639f337c6f49ebf5f2291a8e453cfc15  crates/zero-tv/src/rvsdg_bv.rs
62e67c40dc04ff70ddc18f8f001d81afa97fd1e96133360d3c7fc2485b715ceb  crates/zero-tv/src/smt2.rs
57095b752145a538b1f3571fd6c97a664b56c5dd031f6141bd703a19b9aa1dc8  crates/zero-tv/src/x86_bv.rs
2e091f6bfa036a2f844a5d44a5d8fe67544c395bf6a103649c0e47eb9cf8c967  crates/zero-tv/src/x86_decode/decode.rs
ad05456d97f2db29ef43fc8bc9696aaf2c592815ded9614495857aec95b876e8  crates/zero-tv/src/x86_decode/mem.rs
6cad0fdfe96b01733df6d841fbe28cc5b2fa5f9a290307ae1e033ddce6760542  crates/zero-tv/src/x86_decode/mod.rs
b5d324ecc6dc8a36d67e968d03bcef4789cf680fc9a58ddb92b6f1f40f87ecd1  crates/zero-tv/src/x86_decode/scalar.rs
43449612a3550a547894b91b4e7e7eb1f7f2b6d3ca2d1497a7d60827c572dc22  crates/zero-tv/src/x86_decode/vex.rs
76887a97ee534ef52afc76a86a7d40c240eec46abc99146468335f2219ec91fb  lean/ZeroAxioms.lean
4604e55825d8803f76b0e5b05e1545fdad80e8357a53e41faf75ccdb868793b1  lean/ZeroTcbSpec.lean
```
