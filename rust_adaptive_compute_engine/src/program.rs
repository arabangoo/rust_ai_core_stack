//! 계산을 적는 방법과, 그것을 장치가 실행할 단계로 바꾸는 과정. 어텐션 말고는 모두 행마다 독립이다.

use crate::error::{Error, Result};
use crate::weight::Weight;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// 프로그램 안의 값 하나. 만든 [`ProgramBuilder`]에서만 뜻이 있다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Value(usize);

/// 원소 하나를 받아 하나를 내는 연산.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Unary {
    Silu,
    /// tanh 근사식을 쓰는 GELU.
    GeluTanh,
    Relu,
    Sigmoid,
    Tanh,
    Exp,
    Abs,
    Square,
    /// 상수를 곱한다.
    Scale(f32),
    /// 상수를 더한다.
    Offset(f32),
}

/// 같은 폭의 두 값을 원소별로 합치는 연산.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Min,
    Max,
}

/// 인과 어텐션의 모양. 머리 하나의 폭은 질의의 폭을 `heads`로 나눈 값이다.
///
/// 행 하나가 자리 하나다. 자기보다 앞선 자리와 자기 자신만 본다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attention {
    /// 질의 머리 수.
    pub heads: usize,
    /// 키와 값의 머리 수. `heads`를 나누어떨어뜨려야 한다. 질의 머리들이 고르게 나눠 쓴다.
    pub kv_heads: usize,
    /// 회전 위치 부호의 밑. 머리의 앞쪽 절반과 뒤쪽 절반을 짝지어 돌린다. `None`이면 돌리지 않는다.
    pub rotary_base: Option<f32>,
}

#[derive(Debug, Clone)]
enum Node {
    Input,
    Constant(Arc<[f32]>),
    MatMul(usize, Weight),
    /// 값, 엡실론, 따로 정규화할 묶음 수.
    RmsNorm(usize, f32, usize),
    /// 질의, 키, 값.
    Attention([usize; 3], Attention),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
}

/// 계산 하나. [`crate::Engine::compile`]에 넘긴다.
#[derive(Debug, Clone)]
pub struct Program {
    nodes: Vec<Node>,
    widths: Vec<usize>,
    output: usize,
}

impl Node {
    /// 원소별로 합칠 수 없는 연산이 읽는 값들. 원소별 연산이면 비어 있다.
    fn kernel_inputs(&self) -> &[usize] {
        match self {
            Node::MatMul(x, _) | Node::RmsNorm(x, ..) => std::slice::from_ref(x),
            Node::Attention(x, _) => x,
            _ => &[],
        }
    }
}

/// [`Program`]을 만든다. [`Self::attention`]을 뺀 모든 연산은 한 행의 값만 읽는다.
#[derive(Debug, Clone)]
pub struct ProgramBuilder {
    nodes: Vec<Node>,
    widths: Vec<usize>,
}

impl ProgramBuilder {
    /// 한 행에 `input_width`개 값이 들어오는 프로그램을 시작한다.
    pub fn new(input_width: usize) -> Self {
        Self {
            nodes: vec![Node::Input],
            widths: vec![input_width],
        }
    }

    pub fn input(&self) -> Value {
        Value(0)
    }

    /// 모든 행이 함께 쓰는 벡터. 편향이나 채널별 배율에 쓴다.
    pub fn constant(&mut self, values: impl Into<Arc<[f32]>>) -> Value {
        let values = values.into();
        let width = values.len();
        self.push(Node::Constant(values), width)
    }

    pub fn matmul(&mut self, x: Value, weight: &Weight) -> Result<Value> {
        let width = self.width(x)?;
        if width != weight.inputs {
            return Err(Error::Shape(format!(
                "matmul input is {width} wide, weight takes {}",
                weight.inputs
            )));
        }
        Ok(self.push(Node::MatMul(x.0, weight.clone()), weight.outputs))
    }

    /// 행마다 `x / sqrt(mean(x^2) + eps)`. 채널별 배율은 [`Self::constant`]를 곱해 만든다.
    pub fn rms_norm(&mut self, x: Value, eps: f32) -> Result<Value> {
        self.grouped_rms_norm(x, 1, eps)
    }

    /// 한 행을 같은 폭의 묶음으로 나눠 따로 정규화한다. 어텐션의 머리마다 정규화할 때 쓴다.
    pub fn grouped_rms_norm(&mut self, x: Value, groups: usize, eps: f32) -> Result<Value> {
        let width = self.width(x)?;
        if groups == 0 || !width.is_multiple_of(groups) {
            return Err(Error::Shape(format!(
                "a {width}-wide value cannot be normalized in {groups} groups"
            )));
        }
        Ok(self.push(Node::RmsNorm(x.0, eps, groups), width))
    }

    /// 인과 어텐션. 키와 값을 [`crate::Sequence`]에 쌓고, 지금까지 쌓인 모든 자리를 본다.
    ///
    /// 결과의 폭은 질의의 폭과 같다. 키와 값은 16비트 부동소수점으로 저장한다. 이 연산이 든 프로그램은
    /// [`crate::Kernel::extend`]로 실행하며, 행을 두 장치에 나누지 않는다.
    pub fn attention(&mut self, q: Value, k: Value, v: Value, shape: Attention) -> Result<Value> {
        let (qw, kw, vw) = (self.width(q)?, self.width(k)?, self.width(v)?);
        let Attention {
            heads, kv_heads, ..
        } = shape;
        let fits = heads > 0
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && qw.is_multiple_of(heads)
            && (qw / heads).is_multiple_of(2)
            && kw == qw / heads * kv_heads
            && vw == kw;
        if !fits {
            return Err(Error::Shape(format!(
                "attention with {heads} query heads and {kv_heads} key heads cannot use \
                 {qw}-, {kw}-, and {vw}-wide queries, keys, and values"
            )));
        }
        if shape
            .rotary_base
            .is_some_and(|b| !(b.is_finite() && b > 0.0))
        {
            return Err(Error::Shape("the rotary base must be positive".into()));
        }
        Ok(self.push(Node::Attention([q.0, k.0, v.0], shape), qw))
    }

    pub fn unary(&mut self, op: Unary, x: Value) -> Result<Value> {
        let width = self.width(x)?;
        Ok(self.push(Node::Unary(op, x.0), width))
    }

    pub fn binary(&mut self, op: Binary, a: Value, b: Value) -> Result<Value> {
        let (wa, wb) = (self.width(a)?, self.width(b)?);
        if wa != wb {
            return Err(Error::Shape(format!(
                "{op:?} operands are {wa} and {wb} wide"
            )));
        }
        Ok(self.push(Node::Binary(op, a.0, b.0), wa))
    }

    pub fn finish(self, output: Value) -> Result<Program> {
        if self.width(output)? == 0 || self.widths[0] == 0 {
            return Err(Error::Shape("program widths must be positive".into()));
        }
        Ok(Program {
            nodes: self.nodes,
            widths: self.widths,
            output: output.0,
        })
    }

    fn push(&mut self, node: Node, width: usize) -> Value {
        self.nodes.push(node);
        self.widths.push(width);
        Value(self.nodes.len() - 1)
    }

    fn width(&self, v: Value) -> Result<usize> {
        self.widths
            .get(v.0)
            .copied()
            .ok_or_else(|| Error::Shape("value belongs to another program".into()))
    }
}

impl Program {
    /// SiLU 게이트 피드포워드: `down(silu(gate(x)) * up(x))`.
    pub fn gated_ffn(gate: &Weight, up: &Weight, down: &Weight) -> Result<Self> {
        let mut b = ProgramBuilder::new(gate.inputs);
        let x = b.input();
        let g = b.matmul(x, gate)?;
        let u = b.matmul(x, up)?;
        let g = b.unary(Unary::Silu, g)?;
        let h = b.binary(Binary::Mul, g, u)?;
        let out = b.matmul(h, down)?;
        b.finish(out)
    }

    /// 행렬 곱 하나.
    pub fn matmul(weight: &Weight) -> Result<Self> {
        let mut b = ProgramBuilder::new(weight.inputs);
        let x = b.input();
        let out = b.matmul(x, weight)?;
        b.finish(out)
    }

    pub fn input_width(&self) -> usize {
        self.widths[0]
    }
    pub fn output_width(&self) -> usize {
        self.widths[self.output]
    }

    /// 가중치 바이트의 합. 장치 하나가 가질 사본의 크기와 거의 같다.
    pub fn weight_bytes(&self) -> usize {
        self.weights().map(Weight::bytes).sum()
    }

    pub(crate) fn weights(&self) -> impl Iterator<Item = &Weight> {
        self.nodes.iter().filter_map(|n| match n {
            Node::MatMul(_, w) => Some(w),
            _ => None,
        })
    }

    /// 연산 구조와 형상과 형식이 같으면 같은 값. 가중치 내용은 보지 않는다.
    pub(crate) fn signature(&self) -> u64 {
        let mut h = Fnv(0xcbf2_9ce4_8422_2325);
        self.widths.hash(&mut h);
        self.output.hash(&mut h);
        for n in &self.nodes {
            match n {
                Node::Input => 0u8.hash(&mut h),
                Node::Constant(_) => 1u8.hash(&mut h),
                Node::MatMul(x, w) => (2u8, x, w.format).hash(&mut h),
                Node::RmsNorm(x, _, groups) => (3u8, x, groups).hash(&mut h),
                Node::Attention(x, a) => (6u8, x, a.heads, a.kv_heads).hash(&mut h),
                Node::Unary(op, x) => {
                    let id: String = format!("{op:?}");
                    (4u8, x, id.split('(').next()).hash(&mut h)
                }
                Node::Binary(op, a, b) => (5u8, a, b, *op as u8).hash(&mut h),
            }
        }
        h.0
    }

    /// 실행 단계로 바꾼다. 이어진 원소별 연산은 한 단계로 합친다.
    pub(crate) fn lower(&self) -> Plan {
        Lowering::new(self).run()
    }
}

/// 실행마다 값이 같은 해시. 프로파일을 파일에 남기려면 필요하다.
struct Fnv(u64);
impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// 원소별 단계가 읽을 수 있는 서로 다른 값의 수. GPU의 버퍼 묶음 기본 한도에서 나온다.
const MAX_LEAVES: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    Input,
    Slot(usize),
}

#[derive(Debug, Clone)]
pub(crate) enum Leaf {
    Value(Source),
    Constant(Arc<[f32]>),
}

/// 후위 표기 명령. 스택 하나로 계산한다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Instr {
    Leaf(usize),
    Unary(Unary),
    Binary(Binary),
}

#[derive(Debug, Clone)]
pub(crate) enum Op {
    /// `Plan::weights`의 번호.
    MatMul {
        src: Source,
        weight: usize,
    },
    RmsNorm {
        src: Source,
        eps: f32,
        groups: usize,
    },
    Attention {
        q: Source,
        k: Source,
        v: Source,
        shape: Attention,
        /// `Plan::memories`의 번호.
        memory: usize,
    },
    Map {
        leaves: Vec<Leaf>,
        code: Vec<Instr>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct Stage {
    pub op: Op,
    pub width: usize,
    /// 결과를 둘 자리. 마지막 단계는 `None`이고 출력에 바로 쓴다.
    pub slot: Option<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct Plan {
    pub input_width: usize,
    pub output_width: usize,
    pub stages: Vec<Stage>,
    /// 자리마다 필요한 최대 폭.
    pub slots: Vec<usize>,
    pub weights: Vec<Weight>,
    /// 어텐션마다 키와 값을 쌓는 자리의 모양.
    pub memories: Vec<MemoryShape>,
}

/// 키와 값을 쌓는 자리의 모양.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryShape {
    pub heads: usize,
    pub dim: usize,
}

struct Lowering<'a> {
    p: &'a Program,
    materialized: Vec<bool>,
}

impl<'a> Lowering<'a> {
    fn new(p: &'a Program) -> Self {
        let mut uses = vec![0usize; p.nodes.len()];
        let mut materialized = vec![false; p.nodes.len()];
        materialized[p.output] = true;
        // 출력에서 닿는 노드만 센다. 쓰이지 않는 연산은 여기서 사라진다.
        let mut live = vec![false; p.nodes.len()];
        live[p.output] = true;
        for i in (0..p.nodes.len()).rev() {
            if !live[i] {
                continue;
            }
            match &p.nodes[i] {
                Node::Input | Node::Constant(_) => {}
                node @ (Node::MatMul(..) | Node::RmsNorm(..) | Node::Attention(..)) => {
                    for &x in node.kernel_inputs() {
                        live[x] = true;
                        materialized[x] = true;
                    }
                    materialized[i] = true;
                }
                Node::Unary(_, x) => {
                    live[*x] = true;
                    uses[*x] += 1;
                }
                Node::Binary(_, a, b) => {
                    for x in [a, b] {
                        live[*x] = true;
                        uses[*x] += 1;
                    }
                }
            }
        }
        for i in 0..p.nodes.len() {
            materialized[i] = live[i] && (materialized[i] || uses[i] > 1);
        }
        materialized[0] = false;
        Self { p, materialized }
    }

    /// 노드가 읽는 확정된 값들. 여섯 개를 넘으면 안쪽 식을 따로 확정한다.
    fn settle(&mut self, i: usize) -> Vec<usize> {
        let children: Vec<usize> = match &self.p.nodes[i] {
            Node::Unary(_, x) => vec![*x],
            Node::Binary(_, a, b) => vec![*a, *b],
            _ => return vec![],
        };
        let mut sets: Vec<(usize, Vec<usize>)> = children
            .into_iter()
            .map(|c| (c, self.leaves_of(c)))
            .collect();
        loop {
            let mut all: Vec<usize> = sets.iter().flat_map(|(_, s)| s.clone()).collect();
            all.sort_unstable();
            all.dedup();
            if all.len() <= MAX_LEAVES {
                return all;
            }
            let big = sets
                .iter_mut()
                .max_by_key(|(_, s)| s.len())
                .expect("binary node");
            self.materialized[big.0] = true;
            big.1 = vec![big.0];
        }
    }

    fn leaves_of(&mut self, i: usize) -> Vec<usize> {
        if self.is_leaf(i) {
            vec![i]
        } else {
            self.settle(i)
        }
    }

    fn is_leaf(&self, i: usize) -> bool {
        self.materialized[i] || matches!(self.p.nodes[i], Node::Input | Node::Constant(_))
    }

    fn emit(&self, i: usize, leaves: &mut Vec<usize>, code: &mut Vec<Instr>, root: bool) {
        if !root && self.is_leaf(i) || matches!(self.p.nodes[i], Node::Input | Node::Constant(_)) {
            let at = leaves.iter().position(|&l| l == i).unwrap_or_else(|| {
                leaves.push(i);
                leaves.len() - 1
            });
            code.push(Instr::Leaf(at));
            return;
        }
        match self.p.nodes[i] {
            Node::Unary(op, x) => {
                self.emit(x, leaves, code, false);
                code.push(Instr::Unary(op));
            }
            Node::Binary(op, a, b) => {
                self.emit(a, leaves, code, false);
                self.emit(b, leaves, code, false);
                code.push(Instr::Binary(op));
            }
            _ => unreachable!("matmul and norm results are always materialized"),
        }
    }

    fn run(mut self) -> Plan {
        let n = self.p.nodes.len();
        for i in 0..n {
            if self.materialized[i] || i == self.p.output {
                self.settle(i);
            }
        }
        // 단계마다 읽는 노드를 먼저 모아야 자리를 언제 비울지 알 수 있다.
        struct Draft {
            node: usize,
            reads: Vec<usize>,
            code: Vec<Instr>,
        }
        let mut drafts = Vec::new();
        for i in 0..n {
            let is_output = i == self.p.output;
            if !self.materialized[i] && !is_output {
                continue;
            }
            match &self.p.nodes[i] {
                node @ (Node::MatMul(..) | Node::RmsNorm(..) | Node::Attention(..)) => {
                    // 상수를 행렬 곱에 바로 넣으면 먼저 행마다 펼친다.
                    drafts.push(Draft {
                        node: i,
                        reads: node.kernel_inputs().to_vec(),
                        code: vec![],
                    });
                }
                Node::Constant(_) | Node::Input if !is_output && !self.fed_to_kernel(i) => {}
                Node::Input if !is_output => {}
                _ => {
                    let (mut reads, mut code) = (vec![], vec![]);
                    self.emit(i, &mut reads, &mut code, true);
                    drafts.push(Draft {
                        node: i,
                        reads,
                        code,
                    });
                }
            }
        }
        let last_read = |node: usize| drafts.iter().rposition(|d| d.reads.contains(&node));
        let mut slot_of = vec![None; n];
        let mut slots: Vec<usize> = vec![];
        let mut free: Vec<usize> = vec![];
        let mut stages = vec![];
        let mut weights = vec![];
        let mut memories = vec![];
        for (at, d) in drafts.iter().enumerate() {
            let width = self.p.widths[d.node];
            let slot = (at + 1 < drafts.len()).then(|| {
                let s = free.pop().unwrap_or_else(|| {
                    slots.push(0);
                    slots.len() - 1
                });
                slots[s] = slots[s].max(width);
                s
            });
            let source = |i: usize| slot_of[i].map_or(Source::Input, Source::Slot);
            let op = match &self.p.nodes[d.node] {
                Node::MatMul(x, w) => {
                    weights.push(w.clone());
                    Op::MatMul {
                        src: source(*x),
                        weight: weights.len() - 1,
                    }
                }
                Node::RmsNorm(x, eps, groups) => Op::RmsNorm {
                    src: source(*x),
                    eps: *eps,
                    groups: *groups,
                },
                Node::Attention([q, k, v], shape) => {
                    memories.push(MemoryShape {
                        heads: shape.kv_heads,
                        dim: width / shape.heads,
                    });
                    Op::Attention {
                        q: source(*q),
                        k: source(*k),
                        v: source(*v),
                        shape: *shape,
                        memory: memories.len() - 1,
                    }
                }
                _ => Op::Map {
                    leaves: d
                        .reads
                        .iter()
                        .map(|&i| match (&self.p.nodes[i], slot_of[i]) {
                            (Node::Constant(c), _) => Leaf::Constant(c.clone()),
                            _ => Leaf::Value(source(i)),
                        })
                        .collect(),
                    code: d.code.clone(),
                },
            };
            stages.push(Stage { op, width, slot });
            slot_of[d.node] = slot;
            let mut done: Vec<usize> = d.reads.clone();
            done.push(d.node);
            for r in done {
                if last_read(r).is_none_or(|l| l <= at)
                    && let Some(s) = slot_of[r].take()
                {
                    free.push(s);
                }
            }
        }
        Plan {
            input_width: self.p.input_width(),
            output_width: self.p.output_width(),
            stages,
            slots,
            weights,
            memories,
        }
    }

    fn fed_to_kernel(&self, i: usize) -> bool {
        self.p
            .nodes
            .iter()
            .enumerate()
            .any(|(at, n)| self.materialized[at] && n.kernel_inputs().contains(&i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weight(i: usize, o: usize) -> Weight {
        Weight::from_f32(i, o, &vec![0.5; i * o]).unwrap()
    }

    #[test]
    fn ffn_becomes_four_stages_with_one_fused_map() {
        let p = Program::gated_ffn(&weight(4, 8), &weight(4, 8), &weight(8, 4)).unwrap();
        let plan = p.lower();
        assert_eq!(plan.stages.len(), 4);
        let Op::Map { leaves, code } = &plan.stages[2].op else {
            panic!("fused map expected")
        };
        assert_eq!((leaves.len(), code.len()), (2, 4));
        assert_eq!(plan.stages[3].slot, None);
        assert_eq!(plan.slots, vec![8, 8, 8]);
    }

    #[test]
    fn unused_nodes_disappear_and_slots_are_reused() {
        let mut b = ProgramBuilder::new(4);
        let x = b.input();
        b.matmul(x, &weight(4, 999)).unwrap();
        let mut v = x;
        for _ in 0..5 {
            v = b.matmul(v, &weight(4, 4)).unwrap();
        }
        let plan = b.finish(v).unwrap().lower();
        assert_eq!(plan.stages.len(), 5);
        assert_eq!(plan.slots.len(), 2);
    }

    #[test]
    fn wide_expressions_are_cut_to_the_leaf_limit() {
        let mut b = ProgramBuilder::new(4);
        let x = b.input();
        let mut sum = x;
        for i in 0..20 {
            let c = b.constant(vec![i as f32; 4]);
            sum = b.binary(Binary::Add, sum, c).unwrap();
        }
        let plan = b.finish(sum).unwrap().lower();
        assert!(plan.stages.len() > 1);
        for s in &plan.stages {
            let Op::Map { leaves, .. } = &s.op else {
                panic!()
            };
            assert!(leaves.len() <= MAX_LEAVES);
        }
    }

    #[test]
    fn mismatched_widths_are_rejected() {
        let mut b = ProgramBuilder::new(4);
        let x = b.input();
        let y = b.matmul(x, &weight(4, 8)).unwrap();
        assert!(b.binary(Binary::Add, x, y).is_err());
        assert!(b.matmul(y, &weight(4, 8)).is_err());
    }

    #[test]
    fn signature_ignores_values_but_not_shapes() {
        let a = Program::matmul(&weight(4, 8)).unwrap();
        let same = Program::matmul(&Weight::from_f32(4, 8, &[1.0; 32]).unwrap()).unwrap();
        assert_eq!(a.signature(), same.signature());
        assert_ne!(
            a.signature(),
            Program::matmul(&weight(8, 4)).unwrap().signature()
        );
    }
}
