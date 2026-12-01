use shi_syssim::{OpsConfig, OpsSwarm};

fn main() {
    println!("=== 作战级蜂群：基础动态 ===");
    println!("{:<6} {:>6} {:>7} {:>7} {:>7} {:>8} {:>8} {:>8} {:>8}",
        "噪声", "压制", "尝试", "成功", "违规", "无信号", "已过期", "完成率", "钟误差");
    println!("{}", "-".repeat(78));

    for noise in [0usize, 5, 20, 50] {
        let mut s = OpsSwarm::new(OpsConfig {
            n_drones: 90,
            n_targets: 15,
            noise_marks: noise,
            ..Default::default()
        });
        for _ in 0..1500 {
            s.step();
        }
        println!(
            "{:<6} {:>6} {:>7} {:>7} {:>7} {:>8} {:>8} {:>7.1}% {:>8.2}",
            noise,
            s.stats.suppressions,
            s.stats.strike_attempts,
            s.stats.strike_success,
            s.stats.seq_violations,
            s.stats.reject_no_signal,
            s.stats.reject_expired,
            s.mission_success() * 100.0,
            s.stats.mean_clock_error()
        );
    }

    println!();
    println!("=== 通信信道数影响 ===");
    println!("{:<10} {:>12} {:>10} {:>12}", "信道数", "任务完成", "压制", "突击成功");
    println!("{}", "-".repeat(48));
    for ch in [1usize, 2, 5, 10, 20, 40] {
        let mut s = OpsSwarm::new(OpsConfig {
            n_drones: 90,
            n_targets: 15,
            n_channels: ch,
            ..Default::default()
        });
        for _ in 0..1500 {
            s.step();
        }
        println!(
            "{:<10} {:>11.1}% {:>10} {:>12}",
            ch,
            s.mission_success() * 100.0,
            s.stats.suppressions,
            s.stats.strike_success
        );
    }

    println!();
    println!("=== 角色配比影响 ===");
    println!("{:<16} {:>12} {:>10} {:>12}", "侦察/压制/突击", "任务完成", "压制", "突击成功");
    println!("{}", "-".repeat(52));
    for ratio in [(0.2, 0.2), (0.3, 0.3), (0.2, 0.5), (0.5, 0.2)] {
        let mut s = OpsSwarm::new(OpsConfig {
            n_drones: 90,
            n_targets: 15,
            scout_ratio: ratio.0,
            suppressor_ratio: ratio.1,
            ..Default::default()
        });
        for _ in 0..1500 {
            s.step();
        }
        println!(
            "{:<16} {:>11.1}% {:>10} {:>12}",
            format!("{:.0}/{:.0}/{:.0}", ratio.0*100.0, ratio.1*100.0, (1.0-ratio.0-ratio.1)*100.0),
            s.mission_success() * 100.0,
            s.stats.suppressions,
            s.stats.strike_success
        );
    }
}
