/// Returns the tuned Z3 4.15.1 `(check-sat...)` command for `body`.
pub(crate) fn check_sat_tactic_cmd(body: &str, timeout_ms: Option<u32>, simd_bv: bool) -> String {
    if (body.contains("(set-logic ALL)")
        || body.contains("(set-logic QF_BVFP)")
        || body.contains("(set-logic QF_ABVFP)"))
        && let Some(ms) = timeout_ms
        && ms >= 150
    {
        let bb_stage = "(try-for (then simplify ctx-simplify solve-eqs propagate-values elim-uncnstr ackermannize_bv fpa2bv aig bit-blast (if is-propositional sat smt)) ";
        if body.len() > 24_000 {
            let t_smt = (ms / 5).min(80).max(25);
            let t_bb = (ms / 2).min(450).max(60);
            let t_def = ms.saturating_sub(t_smt + t_bb).max(20);
            return format!(
                "(check-sat-using (or-else (try-for (then simplify ctx-simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) propagate-values elim-uncnstr ackermannize_bv smt) {t_smt}) {bb_stage}{t_bb}) (try-for default {t_def})))\n"
            );
        }
        let t_bb = (ms / 2).min(450).max(80);
        let t_def = ms.saturating_sub(t_bb).max(20);
        return format!(
            "(check-sat-using (or-else {bb_stage}{t_bb}) (try-for default {t_def})))\n"
        );
    }
    if body.contains("(set-logic QF_FP)")
        || body.contains("(set-logic QF_BVFP)")
        || body.contains("(_ FloatingPoint")
    {
        return "(check-sat)\n".to_owned();
    }
    if body.contains("(set-logic QF_ABV)")
        && let Some(ms) = timeout_ms
        && ms >= 100
    {
        let has_arx_ops = body.contains("bvlshr")
            && body.contains("bvor")
            && body.contains("bvxor")
            && body.contains("bvadd")
            && body.contains("bvshl");
        let is_arx = has_arx_ops
            && ((ms <= 1_250 && body.len() > 8_192) || (ms <= 1_500 && body.len() > 24_000));
        if is_arx {
            return "(check-sat-using (try-for (then simplify ctx-simplify propagate-values solve-eqs ackermannize_bv smt) 40))\n".to_owned();
        }
        if ms >= 200 {
            let t1_ack = if body.len() <= 2_000 {
                "(then simplify ctx-simplify propagate-values solve-eqs ackermannize_bv smt)"
            } else {
                "(then simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) ackermannize_bv smt)"
            };
            let t2_som = "(then simplify ctx-simplify propagate-values solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) ackermannize_bv smt)";
            let t3_bb = "(then simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) propagate-values elim-uncnstr ackermannize_bv aig bit-blast (if is-propositional sat smt))";
            let t1 = (ms / 6).min(500).max(50);
            if body.len() > 24_000 {
                if ms <= 900 {
                    if body.len() > 200_000 {
                        return "(check-sat-using default)\n".to_owned();
                    }
                    return format!("(check-sat-using (or-else (try-for {t1_ack} 25) default))\n");
                }
                return format!(
                    "(check-sat-using (or-else (try-for default 75) (try-for {t2_som} 550) (try-for {t3_bb} {t1}) (try-for {t1_ack} {t1}) default))\n"
                );
            }
            if body.len() > 16_000 {
                let t_qfbv = t1.min(200);
                return format!(
                    "(check-sat-using (or-else (try-for (then simplify solve-eqs ackermannize_bv qfbv) {t_qfbv}) (try-for {t3_bb} {t1}) (try-for {t1_ack} {t1}) default))\n"
                );
            }
            if body.len() > 8_192 {
                return format!(
                    "(check-sat-using (or-else (try-for {t3_bb} {t1}) (try-for {t1_ack} {t1}) (try-for {t2_som} {t1}) default))\n"
                );
            }
            return format!(
                "(check-sat-using (or-else (try-for {t1_ack} {t1}) (try-for {t2_som} {t1}) (try-for {t3_bb} {t1}) default))\n"
            );
        }
    }
    if body.contains("(set-logic QF_BV)")
        && let Some(ms) = timeout_ms
        && ms >= 200
    {
        let t1 = (ms / 5).min(600).max(200);
        if simd_bv {
            let pipeline = "(then (using-params simplify :flat false :mul2concat true) solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true :mul2concat true) propagate-values elim-uncnstr aig bit-blast sat)";
            return format!("(check-sat-using (or-else (try-for {pipeline} {t1}) default))\n");
        }
        let pipeline = "(then simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) propagate-values elim-uncnstr aig bit-blast sat)";
        if (2_001..=8_192).contains(&body.len()) {
            return format!("(check-sat-using (or-else (try-for {pipeline} {t1}) default))\n");
        }
        let t_smt = if body.len() > 24_000 {
            (ms / 10).min(150).max(80)
        } else {
            (ms / 10).min(240).max(120)
        };
        let smt_probe = "(then simplify ctx-simplify propagate-values solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) smt)";
        return format!(
            "(check-sat-using (or-else (try-for {smt_probe} {t_smt}) (try-for {pipeline} {t1}) default))\n"
        );
    }
    "(check-sat)\n".to_owned()
}
