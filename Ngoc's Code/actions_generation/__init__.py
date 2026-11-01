"""Principled generation of House Way actions (step 2e).

dsl     - the action language: leg thresholds + leg priority order, with a complexity
engine  - FrontPool: any action / House Way evaluated exactly on the Pareto fronts
synth   - regret groups, inverse synthesis (target -> simplest action), greedy
          column-generation selection, base conditions and trees for validation
"""
