//! 导出作战级蜂群轨迹，供研究进度页面演示

use shi_syssim::swarm_ops::DroneState;
use shi_syssim::{OpsConfig, OpsSwarm, Role};
use std::fs;

fn role_code(r: Role) -> i32 {
    match r {
        Role::Scout => 0,
        Role::Suppressor => 1,
        Role::Striker => 2,
    }
}

fn state_code(s: DroneState) -> i32 {
    match s {
        DroneState::Searching => 0,
        DroneState::MovingToTarget => 1,
        DroneState::Working => 2,
        DroneState::Destroyed => 3,
    }
}

fn frame(s: &OpsSwarm) -> String {
    let drones: Vec<String> = s
        .drones
        .iter()
        .map(|d| format!("[{:.0},{:.0},{},{}]", d.x, d.y, role_code(d.role), state_code(d.state)))
        .collect();

    let targets: Vec<String> = s
        .targets
        .iter()
        .map(|t| {
            format!(
                "[{:.0},{:.0},{:.2},{},{},{}]",
                t.x,
                t.y,
                (t.health / t.max_health).max(0.0),
                t.destroyed as i32,
                t.discovered as i32,
                (t.suppress > 0.5) as i32
            )
        })
        .collect();

    // 压制信道电平（归一化到 0-1）
    let levels: Vec<String> = s
        .suppress_levels
        .iter()
        .take(16)
        .map(|v| format!("{:.3}", v / s.config.suppress_amount))
        .collect();

    format!(
        "{{\"t\":{},\"d\":[{}],\"g\":[{}],\"lv\":[{}],\"cov\":{:.3},\"sup\":{},\"lost\":{}}}",
        s.tick,
        drones.join(","),
        targets.join(","),
        levels.join(","),
        s.mission_success(),
        s.stats.suppressions,
        s.stats.drones_lost
    )
}

fn main() {
    // (key, label, n_suppress_channels, decoy_marks, 说明)
    let scenarios: Vec<(&str, &str, usize, usize, &str)> = vec![
        ("good", "通信充足（15 压制信道）", 15, 0, "每个目标独占信道，突击手能确认压制状态"),
        ("bad", "通信不足（仅 1 压制信道）", 1, 0, "15 个目标抢 1 个信道，突击手读到的可能是别人的信号"),
        ("spoof", "被伪造（15 信道 + 假信号）", 15, 6, "敌方写假压制电平，突击手被骗提前冲入"),
    ];

    let ticks = 2400u64;
    let record = 30u64;

    let mut out = String::from("window.OPS_DATA = {\n");
    out.push_str("  \"config\": {\"fieldSize\": 200, \"ticks\": ");
    out.push_str(&ticks.to_string());
    out.push_str("},\n  \"scenarios\": [\n");

    for (idx, (key, label, n_supp, decoy, desc)) in scenarios.iter().enumerate() {
        let mut s = OpsSwarm::new(OpsConfig {
            n_drones: 84,
            n_targets: 15,
            n_suppress_channels: *n_supp,
            decoy_marks: *decoy,
            seed: 3,
            ..Default::default()
        });

        let mut frames = vec![frame(&s)];
        for t in 0..ticks {
            s.step();
            if t % record == 0 {
                frames.push(frame(&s));
            }
        }

        out.push_str("    {\n");
        out.push_str(&format!("      \"key\": \"{}\",\n", key));
        out.push_str(&format!("      \"label\": \"{}\",\n", label));
        out.push_str(&format!("      \"desc\": \"{}\",\n", desc));
        out.push_str(&format!("      \"finalCov\": {:.3},\n", s.mission_success()));
        out.push_str(&format!("      \"suppressions\": {},\n", s.stats.suppressions));
        out.push_str(&format!("      \"lost\": {},\n", s.stats.drones_lost));
        out.push_str(&format!("      \"strikeSucc\": {},\n", s.stats.strike_success));
        out.push_str("      \"frames\": [\n");
        out.push_str(&frames.join(",\n"));
        out.push_str("\n      ]\n    }");
        if idx + 1 < scenarios.len() {
            out.push(',');
        }
        out.push('\n');
    }

    out.push_str("  ]\n};\n");

    fs::create_dir_all("../demo").ok();
    fs::write("../demo/ops_data.js", out).unwrap();
    println!("written demo/ops_data.js");
}
