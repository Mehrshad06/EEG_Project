"""Fill a reporting field for the already frozen equal-weight ensemble; no selection."""
import numpy as np
import extended_evaluation as e
split=e.read(e.p.WORK/'subject_split.json');freeze=e.read(e.BASE/'retrospective_test/frozen_protocol.json');rows={r['name']:r for r in e.read(e.BASE/'comparison.json')};members=freeze['ensemble']['members']
prob=np.mean([e.val_probability(rows[name],split) for name in members],axis=0);truth=e.layout(split['val'])[0]
e.p.save_json(e.BASE/'retrospective_test/ensemble_validation.json',dict(validation=e.p.metrics(truth,prob.argmax(1)),members=members,note='Reporting-only calculation for already frozen members/equal weights; no new model selection or test access'))
print('Frozen ensemble validation reporting field computed',flush=True)
