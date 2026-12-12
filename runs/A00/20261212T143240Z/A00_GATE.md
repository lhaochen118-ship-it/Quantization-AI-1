# A00 gate A-G0 — PASS

- TC-A00-01: PASS — MLP hidden permutation exact; missing inverse is a failing control
- TC-A00-02: PASS — gated MLP paired gate/up permutation exact; unpaired permutation fails
- TC-A00-03: PASS — MHA head permutation (Q,K,V rows + o_proj cols) exact; Q-only permutation fails; V intra-head perm exact
- TC-A00-04: PASS — GQA group-consistent KV+query permutation exact; invalid mappings rejected; RoPE forbids intra-head Q/K perms
- TC-A00-05: PASS — exact permutation changes groupwise quant error only on the grouped (input) axis; gate/up error invariant

```json
{
 "iid_gaussian": {
  "gate_up_identity_err": 2657.4129432738046,
  "gate_up_perm_err_max_absdiff": 9.094947017729282e-13,
  "down_identity_err": 2633.200996650472,
  "down_random_perm_err": {
   "min": 2630.139302276367,
   "median": 2640.4942620550237,
   "max": 2650.2283666164985
  },
  "down_sorted_by_colnorm_err": 2619.392511431228,
  "down_sorted_rel_change": -0.005243992098137973
 },
 "heterogeneous_columns": {
  "gate_up_identity_err": 2634.803695270028,
  "gate_up_perm_err_max_absdiff": 4.547473508864641e-13,
  "down_identity_err": 57940.931554034236,
  "down_random_perm_err": {
   "min": 54928.9212397265,
   "median": 57349.77502958564,
   "max": 58423.54116841234
  },
  "down_sorted_by_colnorm_err": 35476.173922273934,
  "down_sorted_rel_change": -0.38771826805736187
 },
 "passed": true
}
```
