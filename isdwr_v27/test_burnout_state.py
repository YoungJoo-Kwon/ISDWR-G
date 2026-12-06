import numpy as np
from burnout_state import slow_states,DEFAULT,trailing
# work day shortfall = 1, full work; then zero work days
x=np.zeros((40,2,7));x[:10,:,0]=10;x[:10,:,2]=8;x[:10,:,3:6]=8
s=slow_states(x);assert np.isfinite(s).all() and (s>=0).all() and (s<=1).all()
assert np.allclose(s[0],DEFAULT['initial']);assert (s[10]>s[1]).all();assert (s[11]<s[10]).all();assert np.max(s[10]-s[11])<.02
# no demand or work: baseline remains; absent states freeze
z=np.zeros((40,2,7));assert np.allclose(slow_states(z),DEFAULT['initial'])
x[10:,:,6]=24;z=slow_states(x);assert np.allclose(z[10:],z[10])
# causal filter
x2=x.copy();x2[15:,:,0]=100;assert np.allclose(slow_states(x2)[:16],slow_states(x)[:16]);assert np.allclose(trailing(np.ones((5,2,3)),14),1)
print('PASS bounds, causal daily update, rest, no demand, absence freeze, trailing')
