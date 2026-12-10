"""Method-independent episode evidence for LIBERO (used by the experiment harness, not by the LLM).

The same tracker runs inside the CaP LIBERO server and inside the VLA episode runner, so failure
evidence is computed identically for every method:
  * goal predicates of the BDDL task and the fraction satisfied (partial goal completion),
  * per goal-relevant object: was it ever grasped (both fingers in contact), and how high was it lifted,
  * whether any non-goal object was grasped (possible wrong-object / identification failure),
  * the first policy step at which the task's success predicate held.
"""
from __future__ import annotations

import numpy as np


class EpisodeSignals:
    def __init__(self, inner_env):
        self.inner = inner_env
        sim, m = inner_env.sim, inner_env.sim.model
        self.goals = list(inner_env.parsed_problem["goal_state"])
        args = {str(a) for g in self.goals for a in g[1:]}
        self.goal_objects = sorted(a for a in args if a in inner_env.objects_dict)
        # geom -> owning object/fixture name (walk each geom's body up to an object root)
        roots = {inner_env.obj_body_id[n]: n for n in list(inner_env.objects_dict) + list(inner_env.fixtures_dict)}
        self.owner = []
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            while b != 0 and b not in roots:
                b = m.body_parentid[b]
            self.owner.append(roots.get(b))
        self.finger = {}
        for g in range(m.ngeom):
            n = m.geom_id2name(g) or ""
            if n.startswith("gripper0_"):
                if "finger1" in n or "left" in n:
                    self.finger[g] = "L"
                elif "finger2" in n or "right" in n:
                    self.finger[g] = "R"
        self.z0 = {o: self._z(o) for o in inner_env.objects_dict}
        self.ever_grasped: set[str] = set()
        self.max_lift = {o: 0.0 for o in inner_env.objects_dict}
        self.first_success_step = None
        self.n = 0

    def _z(self, obj):
        return float(self.inner.sim.data.body_xpos[self.inner.obj_body_id[obj]][2])

    def grasped(self) -> set[str]:
        d = self.inner.sim.data
        touch: dict[str, set] = {}
        for i in range(d.ncon):
            c = d.contact[i]
            for gs, go in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                side = self.finger.get(gs)
                if side and self.owner[go] is not None:
                    touch.setdefault(self.owner[go], set()).add(side)
        return {o for o, s in touch.items() if len(s) == 2}

    def update(self, policy_step: int, success: bool):
        """Call after every policy env.step (not during the settle steps)."""
        self.n = policy_step
        if success and self.first_success_step is None:
            self.first_success_step = policy_step
        if policy_step % 2 == 0 or success:
            self.ever_grasped |= self.grasped()
            for o in self.max_lift:
                self.max_lift[o] = max(self.max_lift[o], self._z(o) - self.z0[o])

    def goal_status(self) -> dict:
        return {" ".join(map(str, g)): bool(self.inner._eval_predicate(g)) for g in self.goals}

    def summary(self) -> dict:
        gs = self.goal_status()
        objs = set(self.inner.objects_dict)
        return {
            "goal_status": gs,
            "goal_fraction": float(np.mean(list(gs.values()))) if gs else float("nan"),
            "goal_objects": self.goal_objects,
            "goal_objects_grasped": sorted(set(self.goal_objects) & self.ever_grasped),
            "other_objects_grasped": sorted((self.ever_grasped & objs) - set(self.goal_objects)),
            "fixtures_grasped": sorted(self.ever_grasped - objs),
            "max_lift_goal_objects": {o: round(self.max_lift[o], 3) for o in self.goal_objects},
            "first_success_step": self.first_success_step,
        }
