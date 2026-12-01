//! 作战级蜂群：角色分化 + 压制窗口 + 衰减时钟
//!
//! 回答的问题
//! ----------
//! 指挥所被打掉之后，蜂群如何自主组织一次**有流程的攻击**？
//!
//! 目标分配只是其中一环。真实的攻击流程是：
//!
//!     侦察（发现目标） → 压制（打开窗口） → 突击（在窗口内打击）
//!
//! 三个阶段角色不同、时序耦合、且必须无中心协调。
//!
//! 核心机制：衰减即时钟
//! --------------------
//! 压制和突击必须配合——压制只能持续一个窗口，突击必须在窗口内到达。
//! 但没有中心授时、没有 GPS，蜂群怎么知道「压制过去多久了」？
//!
//! **答案：标记的衰减本身就是时钟。**
//!
//! 如果所有节点都知道衰减率 r，那么一块标记的当前强度 s 编码了它写入的时间：
//!
//!     s = A * r^(t - t0)   =>   t - t0 = ln(s / A) / ln(r)
//!
//! 不需要时钟同步，不需要授时——**衰减率就是公共的时间基准**。
//!
//! 这个机制有一个致命弱点：**时钟和信号共用同一个介质**。
//! 介质被污染时，时钟也会被污染。

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use serde::Serialize;

use shi_core::{ChannelSpec, PheromoneField};

/// 角色
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Role {
    /// 侦察：只发现和标记目标
    Scout,
    /// 压制：到达目标后打开攻击窗口
    Suppressor,
    /// 突击：只在窗口内打击
    Striker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DroneState {
    Searching,
    MovingToTarget,
    Working,
    Destroyed,
}

#[derive(Debug, Clone)]
pub struct OpDrone {
    pub x: f64,
    pub y: f64,
    pub role: Role,
    pub state: DroneState,
    pub target: Option<usize>,
    pub hits: u32,
    /// 压制器是否已对本目标完成压制（避免重复写入导致时钟饱和）
    pub done_this_target: bool,
}

#[derive(Debug, Clone)]
pub struct OpTarget {
    pub x: f64,
    pub y: f64,
    pub health: f64,
    pub max_health: f64,
    pub discovered: bool,
    pub destroyed: bool,
    /// 当前压制强度（1.0 = 刚压制，随时间衰减到 0）
    pub suppress: f64,
    /// 真正被压制时的 tick（用于计算时钟误差）
    pub last_suppress_tick: Option<u64>,
    pub strike_attempts: u32,
    pub strike_success: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpsConfig {
    pub n_drones: usize,
    pub n_targets: usize,
    /// 侦察/压制/突击的比例（和为 1）
    pub scout_ratio: f64,
    pub suppressor_ratio: f64,
    /// 目标所在信道数（存在标记）
    pub n_channels: usize,
    /// 压制信道数
    pub n_suppress_channels: usize,
    /// 压制窗口（tick）——压制后多久内可以突击
    pub suppress_window: u64,
    /// 压制标记的衰减率（这是"时钟频率"）
    pub clock_decay: f64,
    /// 压制标记的初始强度
    pub suppress_amount: f64,
    /// 突击门槛：估计的压制剩余时间 > 这个值才突击
    pub strike_threshold: f64,
    /// 突击待机距离：突击手在目标这个距离外等待压制信号
    pub standoff: f64,
    /// 时钟漂移：每个压制信道的实际衰减率相对标称值的偏差（标准差）
    ///
    /// 真实系统里衰减率不会完全一致（温度、湿度、器件差异）。
    /// 突击手用标称衰减率反解时间，漂移会让估计产生**随时间累积**的误差。
    pub clock_drift: f64,
    /// 指挥所存活到哪个 tick（None = 永不失效）
    pub command_post_until: Option<u64>,
    /// 噪声标记（淹没攻击）：每 tick 注入数
    pub noise_marks: usize,
    /// 假标记（注入攻击）：每 tick 注入数
    pub decoy_marks: usize,
    pub field_size: f64,
    pub sense_radius: f64,
    pub attack_radius: f64,
    pub speed: f64,
    pub damage: f64,
    pub seed: u64,
}

impl Default for OpsConfig {
    fn default() -> Self {
        Self {
            n_drones: 90,
            n_targets: 15,
            scout_ratio: 0.3,
            suppressor_ratio: 0.3,
            n_channels: 20,
            n_suppress_channels: 20,
            // 压制窗口必须长于「跨越战场」的时间（field_size / speed ≈ 200 tick），
            // 否则突击无人机永远赶不上 —— 这是模型设计的第一条硬约束。
            // 窗口只需覆盖「站距 → 目标」的时间（standoff/speed = 12 tick），
            // 再加一点余量。窗口缩短后，时钟精度会变成真瓶颈。
            suppress_window: 100,
            clock_decay: 0.99,
            suppress_amount: 100.0,
            strike_threshold: 0.1,
            standoff: 12.0,
            clock_drift: 0.0,
            command_post_until: Some(0), // 默认无指挥
            noise_marks: 0,
            decoy_marks: 0,
            field_size: 200.0,
            sense_radius: 8.0,
            attack_radius: 4.0,
            speed: 1.0,
            damage: 1.0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct OpsStats {
    /// 摧毁的目标数
    pub destroyed: usize,
    /// 突击尝试次数
    pub strike_attempts: u32,
    /// 突击成功（在窗口内）
    pub strike_success: u32,
    /// 时序违规（窗口外突击）
    pub seq_violations: u32,
    /// 时钟误差总和（tick）
    pub clock_error_sum: f64,
    /// 时钟估计次数
    pub clock_estimates: u32,
    /// 压制次数
    pub suppressions: u32,
    /// 拒绝原因：没有时钟信号
    pub reject_no_signal: u32,
    /// 拒绝原因：窗口已过期
    pub reject_expired: u32,
    /// 调试：突击时读到非零信号的次数
    pub seen_signal: u32,
    /// 被防空击落的突击手（攻击了未真正压制的目标）
    pub drones_lost: u32,
    /// 真实压制判断正确的次数
    pub true_suppressed_hits: u32,
}

impl OpsStats {
    pub fn mean_clock_error(&self) -> f64 {
        if self.clock_estimates == 0 {
            0.0
        } else {
            self.clock_error_sum / self.clock_estimates as f64
        }
    }
}

pub struct OpsSwarm {
    pub config: OpsConfig,
    pub drones: Vec<OpDrone>,
    pub targets: Vec<OpTarget>,
    pub presence_field: PheromoneField,
    /// 压制信号：**广播信道**（不是空间场）
    ///
    /// 每个信道一个标量电平，所有目标共用（按 target_id % n_suppress_channels 分配）。
    /// 这就是容量定律的载体：
    /// - 信道数 >= 目标数：每个目标独占信道，突击手能确认「我这个目标被压制了」
    /// - 信道数 < 目标数：多个目标抢同一信道，最新写入者覆盖，
    ///   突击手读到的可能**是别的目标的压制信号**
    pub suppress_levels: Vec<f64>,
    /// 每个信道的实际衰减率（含漂移）
    pub suppress_decay: Vec<f64>,
    pub tick: u64,
    pub stats: OpsStats,
    rng: Pcg64Mcg,
}

impl OpsSwarm {
    pub fn new(config: OpsConfig) -> Self {
        let mut rng = Pcg64Mcg::seed_from_u64(config.seed);
        let size = config.field_size;

        // 角色分配
        let n = config.n_drones;
        let n_scout = (n as f64 * config.scout_ratio).round() as usize;
        let n_supp = (n as f64 * config.suppressor_ratio).round() as usize;
        let mut roles = vec![Role::Striker; n];
        for r in roles.iter_mut().take(n_scout) {
            *r = Role::Scout;
        }
        for r in roles.iter_mut().skip(n_scout).take(n_supp) {
            *r = Role::Suppressor;
        }

        let drones: Vec<OpDrone> = roles
            .into_iter()
            .map(|role| OpDrone {
                x: rng.gen::<f64>() * size,
                y: rng.gen::<f64>() * size,
                role,
                state: DroneState::Searching,
                target: None,
                hits: 0,
                done_this_target: false,
            })
            .collect();

        // 目标
        let min_dist = size / (config.n_targets as f64).sqrt() * 0.55;
        let mut targets: Vec<OpTarget> = Vec::new();
        let mut attempts = 0;
        while targets.len() < config.n_targets && attempts < config.n_targets * 300 {
            attempts += 1;
            let x = rng.gen::<f64>() * size;
            let y = rng.gen::<f64>() * size;
            if targets
                .iter()
                .all(|t| ((t.x - x).powi(2) + (t.y - y).powi(2)).sqrt() >= min_dist)
            {
                targets.push(OpTarget {
                    x,
                    y,
                    health: 3.0,
                    max_health: 3.0,
                    discovered: false,
                    destroyed: false,
                    suppress: 0.0,
                    last_suppress_tick: None,
                    strike_attempts: 0,
                    strike_success: 0,
                });
            }
        }

        let side = (size as usize).max(50);
        let presence_field = PheromoneField::new(
            side,
            side,
            // 存在标记不逐 tick 扩散（代价是 O(通道数 × 格数)，多通道时是主瓶颈），
            // 改为「发现时写一小块高斯斑」来制造可远距离跟随的梯度。
            (0..config.n_channels)
                .map(|_| ChannelSpec::new(0.998, 0.0))
                .collect(),
        );
        // 每个压制信道的实际衰减率 = 标称值 + 漂移
        let suppress_decay: Vec<f64> = (0..config.n_suppress_channels)
            .map(|_| {
                if config.clock_drift > 0.0 {
                    // 简化的正态：均匀分布的和近似
                    let u = (rng.gen::<f64>() + rng.gen::<f64>() + rng.gen::<f64>()
                        + rng.gen::<f64>()
                        - 2.0)
                        * 1.732;
                    (config.clock_decay + u * config.clock_drift).clamp(0.9, 0.9999)
                } else {
                    config.clock_decay
                }
            })
            .collect();

        let n_suppress = config.n_suppress_channels;
        Self {
            config,
            drones,
            targets,
            presence_field,
            suppress_levels: vec![0.0; n_suppress],
            suppress_decay,
            tick: 0,
            stats: OpsStats::default(),
            rng,
        }
    }

    #[inline]
    fn suppress_channel(&self, target: usize) -> usize {
        target % self.config.n_suppress_channels
    }

    #[inline]
    fn presence_channel(&self, target: usize) -> usize {
        target % self.config.n_channels
    }

    /// 用衰减反推经过时间：elapsed = ln(s / A) / ln(r)
    ///
    /// 返回估计的「压制后经过了多少 tick」。
    /// 若标记强度太低（无法估计），返回 None。
    pub fn estimate_elapsed(&self, strength: f64) -> Option<f64> {
        self.estimate_elapsed_on(strength, self.config.clock_decay)
    }

    /// 用指定的衰减率反解时间。
    ///
    /// 突击手只知道**标称**衰减率（clock_decay），不知道每个信道的实际漂移。
    /// 漂移会让估计误差随经过时间累积增长。
    pub fn estimate_elapsed_on(&self, strength: f64, assumed_decay: f64) -> Option<f64> {
        let a = self.config.suppress_amount;
        if strength <= 0.0 || assumed_decay <= 0.0 || assumed_decay >= 1.0 {
            return None;
        }
        if strength >= a {
            return Some(0.0);
        }
        Some((strength / a).ln() / assumed_decay.ln())
    }

    pub fn step(&mut self) {
        let size = self.config.field_size;
        // 读标记的采样半径（比感知半径大，让梯度更平滑）
        let sense_r = 6usize;

        // ---------- 0. 攻击注入 ----------
        if self.config.noise_marks > 0 || self.config.decoy_marks > 0 {
            for _ in 0..self.config.noise_marks {
                let x = self.rng.gen::<f64>() * size;
                let y = self.rng.gen::<f64>() * size;
                let ch = self.rng.gen_range(0..self.config.n_channels);
                self.presence_field.deposit(x, y, ch, 30.0);
            }
            // 假压制标记：打在**真实目标位置**，伪造「该目标已被压制」
            //
            // 为什么必须打在目标上
            // --------------------
            // 初版把假标记撒在随机位置，结果完全不影响时钟——
            // 因为突击手只在目标位置读时钟，撒在别处的假标记读不到。
            // 有意义的攻击是：让突击手**以为**某个没被压制的目标已经压制好了。
            if !self.targets.is_empty() {
                for _ in 0..self.config.decoy_marks {
                    let t = self.rng.gen_range(0..self.targets.len());
                    if self.targets[t].destroyed || !self.targets[t].discovered {
                        continue;
                    }
                    let ch = self.suppress_channel(t);
                    let fake = self.config.suppress_amount
                        * (0.6 + self.rng.gen::<f64>() * 0.35);
                    // 广播写入假电平（覆盖真实电平）
                    self.suppress_levels[ch] = fake;
                }
            }
        }

        // ---------- 1. 压制失效（真实衰减，独立于标记）---------- //

        // ---------- 2. 侦察：发现目标并写标记 ----------
        let sense_r2 = self.config.sense_radius * self.config.sense_radius;
        for d in 0..self.drones.len() {
            if self.drones[d].role != Role::Scout || self.drones[d].state == DroneState::Destroyed {
                continue;
            }
            let (dx, dy) = (self.drones[d].x, self.drones[d].y);
            for t in 0..self.targets.len() {
                if self.targets[t].destroyed || self.targets[t].discovered {
                    continue;
                }
                let d2 = (self.targets[t].x - dx).powi(2) + (self.targets[t].y - dy).powi(2);
                if d2 <= sense_r2 {
                    self.targets[t].discovered = true;
                    let ch = self.presence_channel(t);
                    // 写一块 5x5 的高斯斑，而不是单点：
                    // 单点标记只有靠近才能感知，无人机在 200x200 的场里找不到它。
                    let (tx, ty) = (self.targets[t].x, self.targets[t].y);
                    for oy in -2i32..=2 {
                        for ox in -2i32..=2 {
                            let w = (-((ox * ox + oy * oy) as f64) / 3.0).exp();
                            self.presence_field.deposit(
                                tx + ox as f64,
                                ty + oy as f64,
                                ch,
                                50.0 * w,
                            );
                        }
                    }
                }
            }
        }

        // ---------- 3. 决策 ----------
        //
        // 设计要点：不绑定具体目标，只跟随「存在标记」的梯度移动。
        //
        // 为什么不用目标绑定
        // ------------------
        // 初版让每个无人机绑定一个目标 id，结果压制器压制完在原地重新选中
        // 脚下这个目标，无限重复压制同一个点（1500 tick 压制 2679 次但只覆盖
        // 1-2 个目标）；加了「跳过已压制目标」的过滤后，压制器又找不到目标了
        // （因为每个目标独占一个信道，附近只有一个候选）。
        //
        // 改成纯梯度跟随 + 邻近作用，行为更接近真实的 stigmergy。
        for d in 0..self.drones.len() {
            if self.drones[d].state == DroneState::Destroyed {
                continue;
            }
            if self.drones[d].role == Role::Scout {
                self.drones[d].state = DroneState::Searching;
                continue;
            }
            let has_signal = {
                let (dx, dy) = (self.drones[d].x, self.drones[d].y);
                self.strongest_channel(
                    &self.presence_field,
                    dx,
                    dy,
                    sense_r,
                    self.config.n_channels,
                )
                .is_some()
            };
            self.drones[d].state = if has_signal {
                DroneState::MovingToTarget
            } else {
                DroneState::Searching
            };
        }

        // ---------- 4. 移动 ----------
        let speed = self.config.speed;
        for d in 0..self.drones.len() {
            if self.drones[d].state == DroneState::Destroyed {
                continue;
            }
            let (mut vx, mut vy) = (0.0f64, 0.0f64);

            if self.drones[d].role != Role::Scout {
                let (dx, dy) = (self.drones[d].x, self.drones[d].y);

                // 突击手：先判断最近的已发现目标是否已被压制
                // 未被压制 → 在站距外待机（不靠近）；已压制 → 逼近突击
                let mut may_approach = true;
                if self.drones[d].role == Role::Striker {
                    let mut nearest: Option<(usize, f64)> = None;
                    for t in 0..self.targets.len() {
                        if self.targets[t].destroyed || !self.targets[t].discovered {
                            continue;
                        }
                        let d = (self.targets[t].x - dx).hypot(self.targets[t].y - dy);
                        if nearest.map_or(true, |(_, nd)| d < nd) {
                            nearest = Some((t, d));
                        }
                    }
                    if let Some((t, dist)) = nearest {
                        let sch = self.suppress_channel(t);
                        let s = self.suppress_levels[sch];
                        // 站距外且没有压制信号 → 不靠近
                        may_approach = dist <= self.config.standoff || s > 0.0;
                    }
                }

                if may_approach {
                    if let Some(ch) = self.strongest_channel(
                        &self.presence_field,
                        dx,
                        dy,
                        sense_r,
                        self.config.n_channels,
                    ) {
                        let (gx, gy) = self.presence_field.gradient(dx, dy, ch);
                        let n = (gx * gx + gy * gy).sqrt();
                        if n > 1e-12 {
                            vx = speed * gx / n;
                            vy = speed * gy / n;
                        }
                    }
                }
            }

            if vx == 0.0 && vy == 0.0 {
                let ang = self.rng.gen::<f64>() * std::f64::consts::TAU;
                vx = speed * ang.cos();
                vy = speed * ang.sin();
            }

            self.drones[d].x = (self.drones[d].x + vx).clamp(0.0, size);
            self.drones[d].y = (self.drones[d].y + vy).clamp(0.0, size);
        }

        // ---------- 5. 作用：压制 / 突击（邻近判定）----------
        let ar2 = self.config.attack_radius * self.config.attack_radius;
        for d in 0..self.drones.len() {
            if self.drones[d].state == DroneState::Destroyed {
                continue;
            }
            let role = self.drones[d].role;
            if role == Role::Scout {
                continue;
            }
            let (dx, dy) = (self.drones[d].x, self.drones[d].y);

            // 找攻击半径内最近的目标
            let mut hit: Option<usize> = None;
            let mut best = f64::INFINITY;
            for t in 0..self.targets.len() {
                if self.targets[t].destroyed {
                    continue;
                }
                let d2 = (self.targets[t].x - dx).powi(2) + (self.targets[t].y - dy).powi(2);
                if d2 <= ar2 && d2 < best {
                    best = d2;
                    hit = Some(t);
                }
            }
            let t = match hit {
                Some(t) => t,
                None => continue,
            };

            match role {
                Role::Scout => {}
                Role::Suppressor => {
                    // 目标已被压制（信号还很新）就不再浪费压制
                    let sch = self.suppress_channel(t);
                    // 读该信道的当前电平（广播语义：不是空间读取）
                    let existing = self.suppress_levels[sch];
                    // 注意：假标记会让 existing 变高，压制手就跳过这个目标——
                    // 这正是伪造压制信号的第二个破坏面。
                    if existing < self.config.suppress_amount * 0.5 {
                        self.targets[t].suppress = 1.0;
                        self.targets[t].last_suppress_tick = Some(self.tick);
                        self.stats.suppressions += 1;
                        // 广播写入：覆盖整个信道（后来的覆盖先来的）
                        self.suppress_levels[sch] = self.config.suppress_amount;
                    }
                    self.drones[d].state = DroneState::Working;
                }
                Role::Striker => {
                    let sch = self.suppress_channel(t);
                    // 广播读取：拿到的是该信道上最后一次写入的电平
                    //
                    // 若多个目标共用信道，这个电平可能来自**别的目标** ——
                    // 突击手无法判断「我这个目标到底压没压制」。
                    let strength = self.suppress_levels[sch];

                    if strength > 0.0 {
                        self.stats.seen_signal += 1;
                    }

                    let allowed = match self.estimate_elapsed(strength) {
                        Some(elapsed) => {
                            if let Some(t0) = self.targets[t].last_suppress_tick {
                                let true_elapsed = (self.tick - t0) as f64;
                                self.stats.clock_error_sum += (elapsed - true_elapsed).abs();
                                self.stats.clock_estimates += 1;
                            }
                            let remaining =
                                self.config.suppress_window as f64 - elapsed;
                            let ok = remaining
                                > self.config.strike_threshold
                                    * self.config.suppress_window as f64;
                            if !ok {
                                self.stats.reject_expired += 1;
                            }
                            ok
                        }
                        None => {
                            self.stats.reject_no_signal += 1;
                            false
                        }
                    };

                    self.targets[t].strike_attempts += 1;
                    self.stats.strike_attempts += 1;

                    // 地面真相：目标是否真的处于压制窗口内
                    //
                    // 为什么需要这一步
                    // ----------------
                    // 光有「时钟说可以」不够——时钟可能被骗。
                    // 真实的突击手冲进未压制的目标会被防空打掉。
                    // 这条惩罚让「伪造压制信号」成为致命攻击。
                    let truly_suppressed = self.targets[t]
                        .last_suppress_tick
                        .map(|t0| self.tick.saturating_sub(t0) < self.config.suppress_window)
                        .unwrap_or(false);

                    if allowed && truly_suppressed {
                        self.targets[t].health -= self.config.damage;
                        self.targets[t].strike_success += 1;
                        self.stats.strike_success += 1;
                        self.stats.true_suppressed_hits += 1;
                        self.drones[d].hits += 1;
                        if self.targets[t].health <= 0.0 {
                            self.targets[t].destroyed = true;
                        }
                    } else if allowed && !truly_suppressed {
                        // 被假时钟骗了：冲进未压制目标，被防空击落
                        self.stats.drones_lost += 1;
                        self.drones[d].state = DroneState::Destroyed;
                        self.stats.seq_violations += 1;
                    } else {
                        self.stats.seq_violations += 1;
                    }
                }
            }
        }

        // ---------- 6. 场演化 ----------
        self.presence_field.step();
        // 每个压制信道按自己的衰减率衰减（含漂移）
        for (lv, r) in self.suppress_levels.iter_mut().zip(self.suppress_decay.iter()) {
            *lv *= r;
        }
        self.targets.iter_mut().for_each(|t| {
            t.suppress *= self.config.clock_decay;
        });

        self.stats.destroyed = self.targets.iter().filter(|t| t.destroyed).count();
        self.tick += 1;
    }

    fn strongest_channel(
        &self,
        field: &PheromoneField,
        x: f64,
        y: f64,
        radius: usize,
        n_channels: usize,
    ) -> Option<usize> {
        let mut best = None;
        let mut best_val = 1e-9;
        for ch in 0..n_channels {
            let v = field.sense(x, y, ch, radius, true);
            if v > best_val {
                best_val = v;
                best = Some(ch);
            }
        }
        best
    }

    pub fn mission_success(&self) -> f64 {
        if self.targets.is_empty() {
            return 0.0;
        }
        self.stats.destroyed as f64 / self.targets.len() as f64
    }

    pub fn sequence_accuracy(&self) -> f64 {
        if self.stats.strike_attempts == 0 {
            return 0.0;
        }
        self.stats.strike_success as f64 / self.stats.strike_attempts as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_inversion_is_exact_without_noise() {
        let cfg = OpsConfig::default();
        let s = OpsSwarm::new(cfg);
        // 写入后经过 n tick 的强度
        for elapsed in [0u32, 10, 50, 100] {
            let strength = s.config.suppress_amount * s.config.clock_decay.powi(elapsed as i32);
            let est = s.estimate_elapsed(strength).unwrap();
            assert!(
                (est - elapsed as f64).abs() < 1e-6,
                "elapsed={elapsed} est={est}"
            );
        }
    }

    #[test]
    fn roles_are_assigned_by_ratio() {
        let s = OpsSwarm::new(OpsConfig {
            n_drones: 100,
            scout_ratio: 0.2,
            suppressor_ratio: 0.3,
            ..Default::default()
        });
        let scouts = s.drones.iter().filter(|d| d.role == Role::Scout).count();
        let supp = s.drones.iter().filter(|d| d.role == Role::Suppressor).count();
        assert_eq!(scouts, 20);
        assert_eq!(supp, 30);
    }

    #[test]
    fn suppression_enables_strikes() {
        let mut s = OpsSwarm::new(OpsConfig {
            n_drones: 90,
            n_targets: 10,
            ..Default::default()
        });
        for _ in 0..800 {
            s.step();
        }
        assert!(s.stats.suppressions > 0, "should suppress");
        assert!(s.stats.strike_success > 0, "should strike successfully");
        assert!(s.mission_success() > 0.0);
    }

    #[test]
    fn decoy_suppression_degrades_clock_and_success() {
        let run = |decoy: usize| {
            let mut s = OpsSwarm::new(OpsConfig {
                n_drones: 90,
                n_targets: 15,
                decoy_marks: decoy,
                seed: 0,
                ..Default::default()
            });
            for _ in 0..1500 {
                s.step();
            }
            (s.stats.mean_clock_error(), s.mission_success(), s.stats.drones_lost)
        };
        let (clean_err, _clean_succ, clean_lost) = run(0);
        let (dirty_err, _dirty_succ, dirty_lost) = run(10);
        // 时钟精度受浮点累积误差限制（每 tick 乘 0.99 会有 ~1e-16 的舍入）
        assert!(
            clean_err < 1e-6,
            "clean clock should be near-exact: {clean_err:e}"
        );
        assert_eq!(clean_lost, 0, "no losses without deception");
        assert!(
            dirty_err > clean_err,
            "decoy should pollute clock: {dirty_err:.2}"
        );
        assert!(
            dirty_lost > 0,
            "decoy should cause drones to be shot down"
        );
    }

    #[test]
    fn determinism() {
        let build = || {
            let mut s = OpsSwarm::new(OpsConfig {
                seed: 42,
                noise_marks: 5,
                ..Default::default()
            });
            for _ in 0..300 {
                s.step();
            }
            (s.stats.destroyed, s.stats.strike_success, s.tick)
        };
        assert_eq!(build(), build());
    }
}
