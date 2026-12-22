"""Two-qubit partial trace and independent replica permutation control."""
import numpy as np
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.]);I=np.eye(2)
H=-.7*np.kron(Z,Z)-.4*(np.kron(X,I)+np.kron(I,X))
E,U=np.linalg.eigh(H)
swap=np.eye(16).reshape(2,2,2,2,16).transpose(2,1,0,3,4).reshape(16,16)
for b in [0.,.5,1.,2.]:
    weights=np.exp(-b*E)
    rho=(U*(weights/weights.sum()))@U.T
    red=np.einsum('abcb->ac',rho.reshape(2,2,2,2))
    purity=np.trace(red@red)
    check=np.trace(swap@np.kron(rho,rho))
    np.testing.assert_allclose(check,purity,atol=1e-14,rtol=0)
    print(b,purity,check,-np.log(purity))
