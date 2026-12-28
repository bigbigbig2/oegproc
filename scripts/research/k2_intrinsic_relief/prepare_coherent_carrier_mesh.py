"""C31 reuse actual source mesh exporter unchanged except isolated output arms."""
import inspect,sys
import codec,prepare_mesh as pm
W=codec.W/'C31_coherent_carriers';R=codec.R/'C31_coherent_carriers'
s=inspect.getsource(pm.run);assert s.count("('relief','direct')")==1
s=s.replace("('relief','direct')","('control','harmonic')")
ns=dict(pm.__dict__,W=W,R=R)
exec(compile(s,'actual_original_mesh_export_adapter','exec'),ns)
for mi in map(int,sys.argv[1:]):ns['run'](mi)
