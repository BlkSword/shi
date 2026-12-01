use shi_syssim::{OpsConfig, OpsSwarm, Role};

fn main() {
    let mut s = OpsSwarm::new(OpsConfig {
        n_drones: 90, n_targets: 15, seed: 0,
        ..Default::default()
    });

    // 跑 5 tick，看第一波压制后标记是否可见
    for _ in 0..1500 {
        s.step();
    }
    println!("1500 tick 后：");
    println!("  压制次数: {}", s.stats.suppressions);
    println!("  突击尝试: {}", s.stats.strike_attempts);
    println!("  读到信号: {}", s.stats.seen_signal);
    println!("  无信号:   {}", s.stats.reject_no_signal);
    println!("  突击成功: {}", s.stats.strike_success);
    println!("  任务完成: {:.1}%", s.mission_success() * 100.0);

    // 手动检查：把第一个压制器放到目标 0 上
    let target_pos = (s.targets[0].x, s.targets[0].y);
    println!("
目标 0 位置: ({:.1}, {:.1})", target_pos.0, target_pos.1);

    // 手动 deposit 一个压制标记
    let ch = 0usize % s.config.n_suppress_channels;
    s.suppress_field.deposit(target_pos.0, target_pos.1, ch, s.config.suppress_amount);
    let v = s.suppress_field.sense(target_pos.0, target_pos.1, ch, 1, false);
    println!("手动 deposit 后读取: {:.4}", v);
    println!("estimate_elapsed: {:?}", s.estimate_elapsed(v));

    // 检查 field 尺寸
    println!("
field 尺寸: {}x{}, 通道数 {}", s.suppress_field.width, s.suppress_field.height, s.suppress_field.n_channels);
    println!("目标坐标: x={:.2} y={:.2}", target_pos.0, target_pos.1);
    println!("cell: {:?}", s.suppress_field.cell(target_pos.0, target_pos.1));

    // 数を数える：压制器实际数量
    let n_supp = s.drones.iter().filter(|d| d.role == Role::Suppressor).count();
    let n_strike = s.drones.iter().filter(|d| d.role == Role::Striker).count();
    let n_scout = s.drones.iter().filter(|d| d.role == Role::Scout).count();
    println!("
角色: 侦察 {} 压制 {} 突击 {}", n_scout, n_supp, n_strike);
}
