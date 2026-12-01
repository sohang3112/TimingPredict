>this cnn based model, compared to original gnn model, is it any good? also focusing not on ml but on the domain (vlsi), is there any particular thing we can definitely say this cnn based is better at or at least good enough at while being lighter

Short answer: it’s a useful, much smaller arrival-time predictor, but not a general replacement for the GNN on this evidence.

The comparison uses the same held-out designs, but the CNN predicts only four arrival-time channels per endpoint—not slack. Its average standard R² across the seven designs is 0.71, versus 0.88 for the GNN, and it has a severe synth_ram regression. The report therefore correctly treats it as a negative result for replacing the GNN overall (comparison and judgment, prediction scope).

Where it does look promising: on aes192, the CNN’s mean held-out R² is 0.946 versus the GNN’s 0.822; on usbf_device, it’s 0.941 versus 0.936. So for these tested designs, it appears good at estimating endpoint arrival times—and on aes192, better by this metric. That supports a narrow claim about these designs, not a general claim across VLSI circuits (per-design results).

What “lighter” means here: the CNN has 4,836 parameters versus 224,838 for the GNN, and its cached-tensor forward pass is faster in the recorded CPU timings. But that does not establish a lighter end-to-end flow: cache extraction takes time, caches consume substantial storage, and the reported peak-memory measurements aren’t comparable (resource comparison).

From a VLSI perspective, the defensible potential use is fast, approximate pre-routing endpoint-arrival screening—a candidate to help prioritize further analysis. The repo does not yet show that it reliably identifies critical endpoints, predicts WNS/TNS or slack, or is accurate enough in timing units for timing-closure decisions; the target’s SI scaling is also undocumented (scope and limitations).