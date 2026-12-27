//! 장치별 시간을 `고정 비용 + 행당 비용`으로 보고 나눌 행 수를 고른다.

use std::collections::BTreeMap;

/// 나누는 단위. GPU 타일과 같다.
pub(crate) const STEP: usize = 32;
/// CPU를 쓰는 방식의 시간에 곱해 비교하는 값.
///
/// 내장 GPU는 CPU와 전력을 나눠 쓴다. CPU를 쓰면 이번 호출이 빨라져도 이어지는 GPU 호출과 호출 사이의 다른 코드가
/// 느려지는데, 호출 하나의 시간으로는 이것이 보이지 않는다. 언어 모델에서 호출마다 25% 빨라 보이는 분할만 골랐는데도
/// 전체는 GPU만 쓸 때보다 16% 느렸다. 두 장치의 속도가 비슷하면 이 값을 곱해도 나누는 쪽이 이긴다.
const CPU_COST: f64 = 1.5;
/// CPU 단독보다 이만큼은 빨라야 나눈다. 예측 오차와 측정 잡음을 넘기 위한 여유다.
const MARGIN: f64 = 1.05;
/// 새 관측을 섞는 비율.
const BLEND: f64 = 0.25;
/// 고르지 않은 방식을 다시 재는 데 쓰는 시간의 상한.
const EXPLORE: f64 = 0.01;
/// 다시 재는 일의 최소 비용. 예상 시간이 비슷해도 공짜로 보지 않는다. 이보다 잦으면 재는 일이 부담이 된다.
const LEAST_LOSS: f64 = 0.25;
/// 같은 방식을 다시 재기까지 최소한 이만큼은 실행한다.
const REST: u64 = 8;
/// 모을 수 있는 예산. 예상 시간이 고른 계획의 다섯 배를 넘는 방식은 다시 재지 않는다.
const CREDIT: f64 = 4.0;

/// 초 단위 직선.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Line {
    pub fixed: f64,
    pub per_row: f64,
}

impl Line {
    /// 행 수가 다른 두 측정을 지난다. 잡음 때문에 음수가 나오면 물리적으로 말이 되는 값으로 바꾼다.
    pub fn through((r0, t0): (usize, f64), (r1, t1): (usize, f64)) -> Self {
        let per_row = ((t1 - t0) / (r1 - r0) as f64).max(t1 / r1 as f64 * 0.05);
        Self {
            fixed: (t1 - per_row * r1 as f64).max(0.0),
            per_row,
        }
    }

    fn at(&self, rows: usize) -> f64 {
        if rows == 0 {
            0.0
        } else {
            self.fixed + self.per_row * rows as f64
        }
    }
}

/// 묶음 하나의 성능. 연산 구조와 형상이 같은 묶음은 이 값을 함께 쓴다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Profile {
    pub cpu: Line,
    pub gpu: Line,
    /// 함께 실행할 때 단독 예측보다 몇 배 걸리는지.
    pub cpu_shared: f64,
    pub gpu_shared: f64,
    /// 두 장치를 시작하고 끝을 맞추는 데 드는 시간.
    pub join: f64,
    /// 행이 서로 의존해 나눌 수 없는 묶음. 파일에는 남기지 않는다.
    pub whole: bool,
}

/// 고른 계획과 예측 시간(초).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Choice {
    pub gpu_rows: usize,
    pub predicted: f64,
}

/// 실행 한 번에 걸린 시간(초).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    pub rows: usize,
    pub gpu_rows: usize,
    pub cpu: f64,
    pub gpu: f64,
    pub elapsed: f64,
}

impl Profile {
    pub fn new(cpu: Line, gpu: Line) -> Self {
        // 서로 느려지는 정도와 맞추는 시간의 출발값. 실제 값은 실행하며 배운다.
        Self {
            cpu,
            gpu,
            cpu_shared: 1.15,
            gpu_shared: 1.15,
            join: 2e-4,
            whole: false,
        }
    }

    fn split(&self, rows: usize, gpu_rows: usize) -> f64 {
        let cpu = self.cpu.at(rows - gpu_rows) * self.cpu_shared;
        cpu.max(self.gpu.at(gpu_rows) * self.gpu_shared) + self.join
    }

    /// CPU만, GPU만, 가장 좋은 분할. 한 타일보다 작으면 분할이 없다.
    fn options(&self, rows: usize) -> [Option<Choice>; 3] {
        let split = (1..rows.div_ceil(STEP))
            .map(|i| i * STEP)
            .map(|g| Choice {
                gpu_rows: g,
                predicted: self.split(rows, g),
            })
            .min_by(|a, b| a.predicted.total_cmp(&b.predicted))
            .filter(|_| !self.whole);
        [
            Some(Choice {
                gpu_rows: 0,
                predicted: self.cpu.at(rows),
            }),
            Some(Choice {
                gpu_rows: rows,
                predicted: self.gpu.at(rows),
            }),
            split,
        ]
    }

    /// 방식마다 숨은 비용까지 더한 시간.
    fn costs(options: &[Option<Choice>; 3]) -> [f64; 3] {
        let weights = [CPU_COST, 1.0, CPU_COST * MARGIN];
        std::array::from_fn(|i| options[i].map_or(f64::INFINITY, |c| c.predicted * weights[i]))
    }

    fn best(options: &[Option<Choice>; 3]) -> usize {
        let costs = Self::costs(options);
        (0..3)
            .min_by(|&a, &b| costs[a].total_cmp(&costs[b]))
            .expect("there are three options")
    }

    pub fn choose(&self, rows: usize) -> Choice {
        let options = self.options(rows);
        options[Self::best(&options)].expect("the best option exists")
    }

    /// 실제로 걸린 시간을 반영한다.
    pub fn observe(&mut self, s: Sample) {
        if s.rows == 0 {
            return;
        }
        // 다른 프로그램 때문에 한 번 크게 튄 값이 계획을 뒤집지 못하게 자른다.
        let blend = |old: f64, seen: f64| old + (seen.clamp(old * 0.5, old * 2.0) - old) * BLEND;
        if s.gpu_rows == 0 || s.gpu_rows == s.rows {
            // 단독 기록만 고친다. 함께 실행할 때의 예측은 그대로 두려고 배수를 반대로 옮긴다.
            let (line, shared) = if s.gpu_rows == 0 {
                (&mut self.cpu, &mut self.cpu_shared)
            } else {
                (&mut self.gpu, &mut self.gpu_shared)
            };
            let r = blend(1.0, s.elapsed / line.at(s.rows));
            *line = Line {
                fixed: line.fixed * r,
                per_row: line.per_row * r,
            };
            *shared /= r;
        } else {
            self.cpu_shared = blend(self.cpu_shared, s.cpu / self.cpu.at(s.rows - s.gpu_rows));
            self.gpu_shared = blend(self.gpu_shared, s.gpu / self.gpu.at(s.gpu_rows));
            // 함께 실행할 때가 단독보다 빠를 수는 없다. 그렇게 보이면 단독 기록이 낡은 것이다.
            for (line, shared) in [
                (&mut self.cpu, &mut self.cpu_shared),
                (&mut self.gpu, &mut self.gpu_shared),
            ] {
                if *shared < 1.0 {
                    *line = Line {
                        fixed: line.fixed * *shared,
                        per_row: line.per_row * *shared,
                    };
                    *shared = 1.0;
                }
            }
            self.join += ((s.elapsed - s.cpu.max(s.gpu))
                .max(0.0)
                .min(self.join * 4.0 + 1e-3)
                - self.join)
                * BLEND;
        }
    }

    pub fn encode(&self) -> String {
        let Self {
            cpu,
            gpu,
            cpu_shared,
            gpu_shared,
            join,
            whole: _,
        } = self;
        [
            cpu.fixed,
            cpu.per_row,
            gpu.fixed,
            gpu.per_row,
            *cpu_shared,
            *gpu_shared,
            *join,
        ]
        .map(|v| format!("{v:e}"))
        .join(" ")
    }

    pub fn decode(text: &str) -> Option<Self> {
        let v: Vec<f64> = text
            .split(' ')
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        let [a, b, c, d, cpu_shared, gpu_shared, join] = v[..] else {
            return None;
        };
        let sane = v.iter().all(|v| v.is_finite() && *v >= 0.0);
        (sane && [b, d, cpu_shared, gpu_shared].iter().all(|v| *v > 0.0)).then_some(Self {
            cpu: Line {
                fixed: a,
                per_row: b,
            },
            gpu: Line {
                fixed: c,
                per_row: d,
            },
            cpu_shared,
            gpu_shared,
            join,
            whole: false,
        })
    }
}

/// 다음 실행의 계획을 정한다.
///
/// 고르지 않은 방식의 기록은 온도나 다른 프로그램의 부하가 바뀌면 낡는다. 예산 안에서 가끔
/// 다시 재야 비교가 맞는다. 예상 손해가 작은 방식일수록 자주 잰다.
#[derive(Debug, Clone)]
pub(crate) struct Planner {
    pub profile: Profile,
    pub runs: u64,
    /// 다시 재는 데 쓸 수 있는 시간. 고른 계획 한 번의 시간을 1로 센다.
    credit: f64,
    /// 방식마다 마지막으로 고르거나 잰 때.
    last: [u64; 3],
}

impl Planner {
    pub fn new(profile: Profile) -> Self {
        Self {
            profile,
            runs: 0,
            credit: 0.0,
            last: [0; 3],
        }
    }

    /// 이번에 GPU에 맡길 행 수.
    pub fn next(&mut self, rows: usize) -> usize {
        let options = self.profile.options(rows);
        let best = Profile::best(&options);
        let chosen = options[best].expect("the best option exists");
        self.runs += 1;
        self.credit = (self.credit + EXPLORE).min(CREDIT);
        self.last[best] = self.runs;
        let costs = Profile::costs(&options);
        let stale = (0..3)
            .filter(|&i| self.runs - self.last[i] >= REST)
            .filter_map(|i| Some((i, options[i]?)))
            .map(|(i, o)| {
                let slower = o.predicted / chosen.predicted;
                let loss = slower.max(costs[i] / costs[best]) - 1.0;
                (i, o, loss.max(LEAST_LOSS))
            })
            .filter(|&(_, _, loss)| loss <= self.credit)
            .min_by_key(|&(i, _, _)| self.last[i]);
        let Some((i, option, loss)) = stale else {
            return chosen.gpu_rows;
        };
        self.last[i] = self.runs;
        self.credit -= loss;
        option.gpu_rows
    }
}

/// 행 수의 자릿수마다 따로 배우는 계획.
///
/// 짧은 호출은 고정 비용이, 긴 호출은 행당 비용이 시간을 정한다. 하나로 배우면 짧은 호출의 결과가 긴 호출의 예측을
/// 바꾼다. 모두 처음 잰 값에서 출발한다.
#[derive(Debug)]
pub(crate) struct Sizes {
    measured: Profile,
    planners: BTreeMap<u32, Planner>,
}

impl Sizes {
    pub fn new(measured: Profile) -> Self {
        Self {
            measured,
            planners: BTreeMap::new(),
        }
    }

    fn planner(&mut self, rows: usize) -> &mut Planner {
        self.planners
            .entry(rows.max(1).ilog2())
            .or_insert_with(|| Planner::new(self.measured))
    }

    /// 지금까지 배운 것으로 고르되, 다시 재는 일은 하지 않는다.
    pub fn choose(&mut self, rows: usize) -> Choice {
        self.planner(rows).profile.choose(rows)
    }

    /// 이번에 GPU에 맡길 행 수.
    pub fn next(&mut self, rows: usize) -> usize {
        self.planner(rows).next(rows)
    }

    pub fn observe(&mut self, s: Sample) {
        self.planner(s.rows).profile.observe(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(cpu: f64, fixed: f64, gpu: f64) -> Profile {
        let (cpu, gpu) = (
            Line {
                fixed: 0.0,
                per_row: cpu,
            },
            Line {
                fixed,
                per_row: gpu,
            },
        );
        Profile {
            cpu_shared: 1.0,
            gpu_shared: 1.0,
            join: 0.0,
            ..Profile::new(cpu, gpu)
        }
    }

    /// 실제 시간이 `truth`인 장비에서 `runs`번 실행하고, 계획별 횟수와 총시간을 센다.
    fn simulate(planner: &mut Planner, truth: Profile, rows: usize, runs: u32) -> ([u32; 3], f64) {
        let (mut counts, mut total) = ([0; 3], 0.0);
        for _ in 0..runs {
            let g = planner.next(rows);
            let (cpu, gpu) = (truth.cpu.at(rows - g), truth.gpu.at(g));
            let kind = if g == 0 {
                0
            } else if g == rows {
                1
            } else {
                2
            };
            let (cpu, gpu) = if kind == 2 {
                (cpu * truth.cpu_shared, gpu * truth.gpu_shared)
            } else {
                (cpu, gpu)
            };
            let elapsed = cpu.max(gpu) + if kind == 2 { truth.join } else { 0.0 };
            planner.profile.observe(Sample {
                rows,
                gpu_rows: g,
                cpu,
                gpu,
                elapsed,
            });
            counts[kind] += 1;
            total += elapsed;
        }
        (counts, total)
    }

    #[test]
    fn small_work_stays_on_the_cpu() {
        let p = profile(24e-6, 3.4e-3, 20e-6);
        assert_eq!(p.choose(64).gpu_rows, 0);
        assert!((1..1024).contains(&p.choose(1024).gpu_rows));
        assert_eq!(p.choose(1).gpu_rows, 0);
    }

    #[test]
    fn a_much_faster_gpu_takes_everything() {
        assert_eq!(profile(1e-3, 1e-4, 1e-5).choose(512).gpu_rows, 512);
    }

    #[test]
    fn equal_devices_split_in_half() {
        let c = profile(1e-4, 0.0, 1e-4).choose(512);
        assert_eq!(c.gpu_rows, 256);
        assert!((c.predicted - 0.0256).abs() < 1e-9);
    }

    /// GPU가 CPU의 네 배로 빠르면 나눠도 20%만 빨라진다. 전력을 생각하면 GPU만 쓰는 편이 낫고, 다시 재느라 자주
    /// 나눠서도 안 된다.
    #[test]
    fn a_small_gain_is_not_worth_the_power() {
        let truth = profile(4e-4, 0.0, 1e-4);
        assert!(truth.options(512)[2].unwrap().predicted < truth.gpu.at(512) * 0.85);
        assert_eq!(truth.choose(512).gpu_rows, 512);
        let ([_, gpu, _], _) = simulate(&mut Planner::new(truth), truth, 512, 1000);
        assert!(gpu >= 960, "{gpu}");
    }

    /// 행이 서로 의존하는 묶음은 두 장치의 속도가 같아도 나누지 않는다.
    #[test]
    fn dependent_rows_are_never_split() {
        let truth = Profile {
            whole: true,
            ..profile(1e-4, 5e-3, 1e-4)
        };
        let mut planner = Planner::new(truth);
        for rows in [1, 32, 512] {
            let ([.., split], _) = simulate(&mut planner, truth, rows, 2000);
            assert_eq!(split, 0);
        }
    }

    #[test]
    fn a_split_that_loses_in_practice_is_abandoned() {
        // 함께 실행하면 둘 다 2.5배 느려지는 장비.
        let truth = Profile {
            cpu_shared: 2.5,
            gpu_shared: 2.5,
            ..profile(1e-4, 0.0, 1e-4)
        };
        let mut planner = Planner::new(profile(1e-4, 0.0, 1e-4));
        simulate(&mut planner, truth, 512, 40);
        let ([cpu, gpu, split], _) = simulate(&mut planner, truth, 512, 1000);
        assert!(split < 60, "{cpu} {gpu} {split}");
    }

    /// 처음 잰 CPU 기록이 네 배 느리게 틀려 있어도 곧 알아차려야 한다.
    #[test]
    fn a_stale_single_device_record_is_corrected() {
        let truth = profile(1e-5, 6e-3, 2e-5);
        assert_eq!(truth.choose(512).gpu_rows, 0);
        let mut planner = Planner::new(profile(4e-5, 6e-3, 2e-5));
        assert_ne!(planner.profile.choose(512).gpu_rows, 0);
        simulate(&mut planner, truth, 512, 300);
        let ([cpu, ..], _) = simulate(&mut planner, truth, 512, 100);
        assert!(cpu >= 85, "{cpu}");
    }

    #[test]
    fn short_calls_do_not_change_the_plan_for_long_ones() {
        let mut sizes = Sizes::new(profile(1e-4, 0.0, 1e-4));
        let before = sizes.choose(512);
        for _ in 0..50 {
            sizes.observe(Sample {
                rows: 32,
                gpu_rows: 32,
                cpu: 0.0,
                gpu: 0.1,
                elapsed: 0.1,
            });
        }
        assert_eq!(sizes.choose(512), before);
        assert_eq!(sizes.choose(32).gpu_rows, 0);
    }

    #[test]
    fn exploring_costs_about_one_percent() {
        for truth in [
            profile(1e-4, 0.0, 1e-4),
            profile(1e-5, 4e-3, 1e-4),
            profile(1e-3, 1e-4, 1e-5),
        ] {
            let mut planner = Planner::new(truth);
            let best = truth.choose(512).predicted;
            let (_, total) = simulate(&mut planner, truth, 512, 5000);
            assert!(total < best * 5000.0 * 1.02, "{}", total / best / 5000.0);
        }
    }

    #[test]
    fn one_outlier_does_not_flip_the_plan() {
        let mut p = profile(1e-4, 0.0, 1e-4);
        p.observe(Sample {
            rows: 512,
            gpu_rows: 256,
            cpu: 10.0,
            gpu: 0.0256,
            elapsed: 10.0,
        });
        assert!((1..512).contains(&p.choose(512).gpu_rows));
    }

    #[test]
    fn profiles_survive_a_round_trip_and_reject_garbage() {
        let p = Profile::new(
            Line {
                fixed: 0.0,
                per_row: 1e-4,
            },
            Line {
                fixed: 3e-3,
                per_row: 2e-4,
            },
        );
        assert_eq!(Profile::decode(&p.encode()), Some(p));
        for bad in [
            "",
            "1 2 3",
            "1 0 1 1 1 1 1",
            "NaN 1 1 1 1 1 1",
            "a b c d e f g",
        ] {
            assert_eq!(Profile::decode(bad), None);
        }
    }
}
