//! 作战级蜂群：角色分化 + 衰减时钟
//!
//! 三个实验
//! --------
//! E1: 时钟精度 vs 经过时间（体外测试，验证机制本身）
//! E2: 时钟在污染下的精度（假压制标记）
//! E3: 通信容量 → 能支撑多复杂的作战流程

use shi_syssim::{OpsConfig, OpsSwarm};

fn mean_std(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    if v.len() < 2 { return (mean, 0.0); }
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

fn main() {
    // ============ E1: 时钟精度（体外） ============
    println!("=== E1: 衰减时钟的精度（机制验证）===");
    println!("衰减率 0.99，初始强度 100，用 s = A·r^t 反解 t");
    println!();
    println!("{:<10} {:>14} {:>14} {:>12}", "经过时间", "估计值", "绝对误差", "相对误差");
    println!("{}", "-".repeat(54));

    let s = OpsSwarm::new(OpsConfig::default());
    for elapsed in [0u32, 1, 10, 50, 100, 200, 300, 500, 800, 1200] {
        let strength = s.config.suppress_amount * s.config.clock_decay.powi(elapsed as i32);
        match s.estimate_elapsed(strength) {
            Some(est) => {
                let err = (est - elapsed as f64).abs();
                println!(
                    "{:<10} {:>14.2} {:>14.4} {:>11.2}%",
                    elapsed, est, err,
                    if elapsed > 0 { err / elapsed as f64 * 100.0 } else { 0.0 }
                );
            }
            None => println!("{:<10} {:>14}", elapsed, "无信号"),
        }
    }

    // ============ E2: 污染下的时钟 ============
    println!();
    println!("=== E2: 时钟在假标记污染下的精度 ===");
    println!("敌方在压制信道注入假时钟标记（强度 = 0.8×真标记）");
    println!();
    println!("{:<12} {:>14} {:>12} {:>12} {:>12} {:>12}",
        "假标记/tick", "任务完成", "时钟误差", "突击成功", "击落数", "压制次数");
    println!("{}", "-".repeat(78));

    let seeds: Vec<u64> = (0..8).collect();
    for decoy in [0usize, 2, 5, 10] {
        let mut comps = Vec::new();
        let mut errs = Vec::new();
        let mut succs = Vec::new();
        let mut supps = Vec::new();
        let mut losts = Vec::new();
        for &seed in &seeds {
            let mut sw = OpsSwarm::new(OpsConfig {
                n_drones: 90,
                n_targets: 15,
                decoy_marks: decoy,
                seed,
                ..Default::default()
            });
            for _ in 0..1500 { sw.step(); }
            comps.push(sw.mission_success());
            errs.push(sw.stats.mean_clock_error());
            succs.push(sw.stats.strike_success as f64);
            supps.push(sw.stats.suppressions as f64);
            losts.push(sw.stats.drones_lost as f64);
        }
        let (c, cs) = mean_std(&comps);
        let (e, _) = mean_std(&errs);
        let (su, _) = mean_std(&succs);
        let (sp, _) = mean_std(&supps);
        let (lo, _) = mean_std(&losts);
        println!(
            "{:<12} {:>9.1}% ±{:>4.1} {:>12.2} {:>12.1} {:>12.1} {:>12.0}",
            decoy, c * 100.0, cs * 100.0, e, su, lo, sp
        );
    }

    // ============ E3: 通信容量 → 任务复杂度 ============
    println!();
    println!("=== E3: 通信信道数 → 能支撑的作战流程 ===");
    println!();
    println!("{:<10} {:>14} {:>12} {:>12} {:>14}",
        "信道数", "任务完成", "压制完成", "突击成功", "时序准确率");
    println!("{}", "-".repeat(66));

    for ch in [1usize, 2, 3, 5, 8, 15, 20] {
        let mut comps = Vec::new();
        let mut supps = Vec::new();
        let mut succs = Vec::new();
        let mut accs = Vec::new();
        for &seed in &seeds {
            let mut sw = OpsSwarm::new(OpsConfig {
                n_drones: 90,
                n_targets: 15,
                n_channels: ch,
                seed,
                ..Default::default()
            });
            for _ in 0..1500 { sw.step(); }
            comps.push(sw.mission_success());
            supps.push(sw.stats.suppressions as f64);
            succs.push(sw.stats.strike_success as f64);
            accs.push(sw.sequence_accuracy());
        }
        let (c, _) = mean_std(&comps);
        let (sp, _) = mean_std(&supps);
        let (su, _) = mean_std(&succs);
        let (a, _) = mean_std(&accs);
        println!(
            "{:<10} {:>13.1}% {:>12.0} {:>12.0} {:>13.1}%",
            ch, c * 100.0, sp, su, a * 100.0
        );
    }

    // ============ E4: 角色配比 ============
    println!();
    println!("=== E4: 角色配比（侦察/压制/突击）===");
    println!();
    println!("{:<20} {:>14} {:>12} {:>12}", "配比", "任务完成", "压制次数", "突击成功");
    println!("{}", "-".repeat(60));

    for (scout, supp) in [(0.4, 0.2), (0.3, 0.3), (0.2, 0.4), (0.2, 0.2), (0.5, 0.3)] {
        let mut comps = Vec::new();
        let mut supps = Vec::new();
        let mut succs = Vec::new();
        for &seed in &seeds {
            let mut sw = OpsSwarm::new(OpsConfig {
                n_drones: 90,
                n_targets: 15,
                scout_ratio: scout,
                suppressor_ratio: supp,
                seed,
                ..Default::default()
            });
            for _ in 0..1500 { sw.step(); }
            comps.push(sw.mission_success());
            supps.push(sw.stats.suppressions as f64);
            succs.push(sw.stats.strike_success as f64);
        }
        let (c, _) = mean_std(&comps);
        let (sp, _) = mean_std(&supps);
        let (su, _) = mean_std(&succs);
        let striker = 1.0 - scout - supp;
        println!(
            "{:<20} {:>13.1}% {:>12.0} {:>12.0}",
            format!("{:.0}/{:.0}/{:.0}", scout*100.0, supp*100.0, striker*100.0),
            c * 100.0, sp, su
        );
    }
}
