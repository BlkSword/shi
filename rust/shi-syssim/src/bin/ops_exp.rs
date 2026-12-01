//! 作战级蜂群实验（第二版）
//!
//! 修正：压制信号是广播信道，要变的是 n_suppress_channels（不是存在信道）

use shi_syssim::{OpsConfig, OpsSwarm};

fn mean_std(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    if v.len() < 2 { return (mean, 0.0); }
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

struct Run { cov: f64, err: f64, lost: f64, supp: f64, acc: f64, succ: f64 }

fn one(cfg: OpsConfig, ticks: u64) -> Run {
    let mut s = OpsSwarm::new(cfg);
    for _ in 0..ticks { s.step(); }
    Run {
        cov: s.mission_success(),
        err: s.stats.mean_clock_error(),
        lost: s.stats.drones_lost as f64,
        supp: s.stats.suppressions as f64,
        acc: s.sequence_accuracy(),
        succ: s.stats.strike_success as f64,
    }
}

fn main() {
    let seeds: Vec<u64> = (0..10).collect();
    let ticks = 1500u64;
    let base = OpsConfig { n_drones: 90, n_targets: 15, ..Default::default() };

    // ============ E1: 时钟精度（体外） ============
    println!("=== E1: 衰减时钟精度 ===");
    let s = OpsSwarm::new(base.clone());
    println!("{:<10} {:>12} {:>12}", "经过时间", "估计值", "误差");
    for e in [0u32, 10, 50, 100, 500, 1200] {
        let st = s.config.suppress_amount * s.config.clock_decay.powi(e as i32);
        println!("{:<10} {:>12.2} {:>12.6}", e, s.estimate_elapsed(st).unwrap(), 
            (s.estimate_elapsed(st).unwrap() - e as f64).abs());
    }

    // ============ E2: 压制信道数 → 身份混淆 ============
    println!();
    println!("=== E2: 压制信道数（容量定律）===");
    println!("15 个目标共用 N 个广播信道。信道 < 目标数时，突击手读到的可能是别人的压制信号。");
    println!();
    println!("{:<10} {:>14} {:>12} {:>12} {:>12} {:>12}",
        "压制信道", "任务完成", "压制次数", "突击成功", "被击落", "时序准确率");
    println!("{}", "-".repeat(76));
    for n_supp in [1usize, 2, 3, 5, 15, 30] {
        let mut rs = Vec::new();
        for &seed in &seeds {
            rs.push(one(OpsConfig { n_suppress_channels: n_supp, seed, ..base.clone() }, ticks));
        }
        let cov = mean_std(&rs.iter().map(|r| r.cov).collect::<Vec<_>>());
        let sup = mean_std(&rs.iter().map(|r| r.supp).collect::<Vec<_>>());
        let suk = mean_std(&rs.iter().map(|r| r.succ).collect::<Vec<_>>());
        let lst = mean_std(&rs.iter().map(|r| r.lost).collect::<Vec<_>>());
        let acc = mean_std(&rs.iter().map(|r| r.acc).collect::<Vec<_>>());
        println!("{:<10} {:>9.1}% ±{:>4.1} {:>12.1} {:>12.1} {:>12.1} {:>11.1}%",
            n_supp, cov.0*100.0, cov.1*100.0, sup.0, suk.0, lst.0, acc.0*100.0);
    }

    // ============ E3: 时钟漂移 ============
    println!();
    println!("=== E3: 时钟漂移（衰减率不一致）===");
    println!("突击手用标称衰减率 0.99 反解，但实际衰减率有偏差。");
    println!("窗口 100 tick，漂移会让估计误差随时间累积。");
    println!();
    println!("{:<14} {:>14} {:>14} {:>12} {:>12}",
        "漂移幅度", "任务完成", "时钟误差(tick)", "被击落", "压制次数");
    println!("{}", "-".repeat(70));
    for drift in [0.0, 0.0002, 0.0005, 0.001, 0.002] {
        let mut rs = Vec::new();
        for &seed in &seeds {
            rs.push(one(OpsConfig { clock_drift: drift, seed, ..base.clone() }, ticks));
        }
        let cov = mean_std(&rs.iter().map(|r| r.cov).collect::<Vec<_>>());
        let err = mean_std(&rs.iter().map(|r| r.err).collect::<Vec<_>>());
        let lst = mean_std(&rs.iter().map(|r| r.lost).collect::<Vec<_>>());
        let sup = mean_std(&rs.iter().map(|r| r.supp).collect::<Vec<_>>());
        println!("{:<14} {:>9.1}% ±{:>4.1} {:>14.2} {:>12.1} {:>12.1}",
            drift, cov.0*100.0, cov.1*100.0, err.0, lst.0, sup.0);
    }

    // ============ E6: 窗口长度 × 时钟漂移 ============
    println!();
    println!("=== E6: 压制窗口 × 时钟漂移（交互效应）===");
    println!("窗口越短，对时钟精度要求越高。漂移误差超过窗口余量时，协调失效。");
    println!();
    println!("{:<12} {:>12} {:>12} {:>12} {:>12}", "窗口", "漂移0", "漂移0.001", "漂移0.002", "漂移0.004");
    println!("{}", "-".repeat(64));
    for window in [60u64, 100, 200, 400] {
        let mut row = Vec::new();
        for drift in [0.0, 0.001, 0.002, 0.004] {
            let mut rs = Vec::new();
            for &seed in &seeds {
                rs.push(one(OpsConfig {
                    suppress_window: window,
                    clock_drift: drift,
                    seed,
                    ..base.clone()
                }, ticks));
            }
            row.push(mean_std(&rs.iter().map(|r| r.cov).collect::<Vec<_>>()).0);
        }
        println!("{:<12} {:>11.1}% {:>11.1}% {:>11.1}% {:>11.1}%",
            window, row[0]*100.0, row[1]*100.0, row[2]*100.0, row[3]*100.0);
    }

    // ============ E4: 角色配比 ============
    println!();
    println!("=== E4: 角色配比 ===");
    println!();
    println!("{:<20} {:>14} {:>12} {:>12}", "侦察/压制/突击", "任务完成", "压制次数", "被击落");
    println!("{}", "-".repeat(62));
    for (scout, supp) in [(0.4, 0.2), (0.3, 0.3), (0.2, 0.5), (0.2, 0.2), (0.1, 0.5)] {
        let mut rs = Vec::new();
        for &seed in &seeds {
            rs.push(one(OpsConfig {
                scout_ratio: scout, suppressor_ratio: supp, seed, ..base.clone()
            }, ticks));
        }
        let cov = mean_std(&rs.iter().map(|r| r.cov).collect::<Vec<_>>());
        let sup = mean_std(&rs.iter().map(|r| r.supp).collect::<Vec<_>>());
        let lst = mean_std(&rs.iter().map(|r| r.lost).collect::<Vec<_>>());
        println!("{:<20} {:>9.1}% ±{:>4.1} {:>12.1} {:>12.1}",
            format!("{:.0}/{:.0}/{:.0}", scout*100.0, supp*100.0, (1.0-scout-supp)*100.0),
            cov.0*100.0, cov.1*100.0, sup.0, lst.0);
    }

    // ============ E5: 伪造压制信号 ============
    println!();
    println!("=== E5: 伪造压制信号（复合失效）===");
    println!();
    println!("{:<14} {:>14} {:>14} {:>12} {:>12}",
        "假标记/tick", "任务完成", "时钟误差", "被击落", "压制次数");
    println!("{}", "-".repeat(70));
    for decoy in [0usize, 2, 5, 10] {
        let mut rs = Vec::new();
        for &seed in &seeds {
            rs.push(one(OpsConfig { decoy_marks: decoy, seed, ..base.clone() }, ticks));
        }
        let cov = mean_std(&rs.iter().map(|r| r.cov).collect::<Vec<_>>());
        let err = mean_std(&rs.iter().map(|r| r.err).collect::<Vec<_>>());
        let lst = mean_std(&rs.iter().map(|r| r.lost).collect::<Vec<_>>());
        let sup = mean_std(&rs.iter().map(|r| r.supp).collect::<Vec<_>>());
        println!("{:<14} {:>9.1}% ±{:>4.1} {:>14.2} {:>12.1} {:>12.1}",
            decoy, cov.0*100.0, cov.1*100.0, err.0, lst.0, sup.0);
    }
}
