"""Compositional interfaces: typed ports, stochastic maps (Kleisli arrows of the sampling monad), DAG execution.

Category view (see monograph ch. 11):
  objects   = Port specs  (name, dims, unit, measure, horizon)
  morphisms = StochasticMap  f: X ~> Y  implemented as  sample(x_draws, rng) -> y_draws  with PAIRED draws
  composition  (g . f)(x) = integral g(y) f(x, dy)  -> realised by feeding f's draws into g
  monoidal product  f (x) g : X1 x X2 ~> Y1 x Y2  (independent) ; shared scenario index = copy/diagonal morphism
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Mapping
import numpy as np
import networkx as nx


@dataclass(frozen=True)
class Port:
    name: str
    unit: str = "1"
    measure: str = "P"          # 'P' physical, 'Q' risk-neutral, 'n/a'
    horizon_years: float | None = None
    def compatible(self, other: "Port") -> bool:
        return (self.unit, self.measure, self.horizon_years) == (other.unit, other.measure, other.horizon_years)


Draws = dict[str, np.ndarray]    # port name -> array with leading axis = scenario index m


@dataclass
class StochasticMap:
    name: str
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    fn: Callable[[Draws, np.random.Generator], Draws]
    assumptions: tuple[str, ...] = ()
    version: str = "0.1"

    def __call__(self, x: Draws, rng: np.random.Generator) -> Draws:
        for p in self.inputs:
            if p.name not in x: raise KeyError(f"{self.name}: missing input '{p.name}'")
        n = {v.shape[0] for v in x.values()}
        if len(n) != 1: raise ValueError(f"{self.name}: inputs have unequal draw counts {n}: paired draws required")
        y = self.fn({p.name: x[p.name] for p in self.inputs}, rng)
        for p in self.outputs:
            if p.name not in y: raise KeyError(f"{self.name}: did not produce '{p.name}'")
            if y[p.name].shape[0] != next(iter(n)): raise ValueError(f"{self.name}: output '{p.name}' lost the scenario index")
        return {**x, **y}      # carry-through keeps the joint scenario index (the 'diagonal' / copy morphism)

    def then(self, other: "StochasticMap") -> "StochasticMap":
        """Sequential composition with port-type checking."""
        for need in other.inputs:
            have = [o for o in self.outputs + self.inputs if o.name == need.name]
            if not have: continue
            if not have[0].compatible(need):
                raise TypeError(f"{self.name} >> {other.name}: port '{need.name}' {have[0]} vs {need}")
        def fn(x, rng): return other(self(x, rng), rng)
        ins = self.inputs + tuple(p for p in other.inputs if p.name not in {o.name for o in self.outputs} | {i.name for i in self.inputs})
        return StochasticMap(f"({self.name} >> {other.name})", ins, other.outputs + self.outputs, fn, self.assumptions + other.assumptions)

    __rshift__ = then


def identity(*ports: Port) -> StochasticMap:
    return StochasticMap("id", ports, ports, lambda x, rng: {})


def tensor(f: StochasticMap, g: StochasticMap) -> StochasticMap:
    """Monoidal product: runs f and g on disjoint ports with INDEPENDENT randomness (explicit independence assumption)."""
    if {p.name for p in f.outputs} & {p.name for p in g.outputs}: raise ValueError("tensor: overlapping outputs")
    def fn(x, rng):
        r1, r2 = rng.spawn(2)
        return {**f(x, r1), **g(x, r2)}
    return StochasticMap(f"({f.name} (x) {g.name})", f.inputs + g.inputs, f.outputs + g.outputs, fn,
                         f.assumptions + g.assumptions + (f"INDEPENDENCE({f.name},{g.name})",))


class ModelGraph:
    """DAG of StochasticMaps executed in topological order; records lineage for the audit trail."""
    def __init__(self): self.maps: dict[str, StochasticMap] = {}; self.g = nx.DiGraph()

    def add(self, m: StochasticMap) -> "ModelGraph":
        self.maps[m.name] = m; self.g.add_node(m.name)
        for other in self.maps.values():
            if other.name != m.name:
                if {p.name for p in other.outputs} & {p.name for p in m.inputs}: self.g.add_edge(other.name, m.name)
                if {p.name for p in m.outputs} & {p.name for p in other.inputs}: self.g.add_edge(m.name, other.name)
        if not nx.is_directed_acyclic_graph(self.g): raise ValueError("cycle introduced: composition must be acyclic")
        return self

    def run(self, x0: Draws, seed: int) -> tuple[Draws, list[dict]]:
        rng = np.random.default_rng(seed); state = dict(x0); log = []
        for name in nx.topological_sort(self.g):
            m = self.maps[name]; state = m(state, rng)
            log.append({"module": name, "version": m.version, "outputs": [p.name for p in m.outputs], "assumptions": list(m.assumptions)})
        return state, log
