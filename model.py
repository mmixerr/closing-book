"""Вращение обложки. Все величины в СИ, все углы внутри правой части в радианах."""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
BASE=Path(__file__).resolve().parent
FPS=360.
def exp():
    a=np.loadtxt(BASE/'angle_360.csv',delimiter=',',skiprows=1)
    b=np.loadtxt(BASE/'frames.csv',delimiter=',',skiprows=1)
    assert np.allclose(a[:,-1],b[57:301,-1])
    return np.arange(len(a))/FPS,a[:,-1],np.std(b[:57,-1],ddof=1)

def derivatives(angle_deg,n):
    """Центрированная парабола по n кадрам. На краях нет экстраполяции."""
    result=[]
    for k in (1,2):
        v=-savgol_filter(np.deg2rad(angle_deg),n,2,deriv=k,delta=1/FPS)
        v[:n//2]=np.nan
        v[-(n//2):]=np.nan
        result.append(v)
    return result

def sim(m=.238,L=.40,b=.30,theta0=80.787,air=True,visc=False,stop=1.,step=.0005,rho=1.20,mu=1.81e-5):
    """Возвращает t, угол в градусах, скорость и ускорение закрывания, интерполятор.
    visc=True — приближённая добавка тонкого слоя. Не продолжаем до контакта."""
    if not (0<stop<theta0<90 and min(m,L,b,step)>0): raise ValueError("Проверьте параметры")
    lam=3*rho*b*L**2/(16*m) if air else 0.
    def rhs(t,y):
        q,w=y
        acc=(1.5*9.81*np.cos(q)/L-lam*(1+2*np.cos(2*q))*w*w/(2*np.sin(q)**2)
             -(4.5*mu*w/(m*q**3) if visc else 0.))/(1+lam/np.tan(q))
        return [-w,acc]
    def event(t,y):return y[0]-np.deg2rad(stop)
    event.terminal=True
    event.direction=-1
    r=solve_ivp(rhs,[0,8],[np.deg2rad(theta0),0],events=event,rtol=1e-9,atol=1e-11,max_step=step,dense_output=True)
    if not r.t_events[0].size:raise RuntimeError('Не достигнут порог')
    t=np.linspace(0,r.t[-1],int(np.ceil(r.t[-1]/step))+1)
    q,w=r.sol(t)
    return t,np.rad2deg(q),w,rhs(t,[q,w])[1],r.sol

def side_ratio(aspect=.75,N=70):
    """Отношение моментов в вязком пределе. Дивергенция (x^3 grad u) = -x.
    L=1. Открытые торец и бока при p=0, при x=0 поток нулевой.
    Метод конечных объёмов с центральными разностями в центрах ячеек."""
    M=max(4,round(N*aspect))
    dx,dy=1/N,aspect/M
    A=lil_matrix((N*M,N*M))
    x=np.repeat((np.arange(N)+.5)*dx,M)
    for k,s in enumerate(x):
        i,j=divmod(k,M)
        for nei,c,inside in [(k-M,(i*dx)**3/dx**2,i>0),(k+M,((i+1)*dx)**3/dx**2,i<N-1),
                             (k-1,s**3/dy**2,j>0),(k+1,s**3/dy**2,j<M-1)]:
            if inside:A[k,nei]=-c
            A[k,k]+=c if inside else 2*c
    u=spsolve(A.tocsr(),x)
    return np.dot(x,u)*dx*dy/(aspect/8)

def crossing(t,a,q):
    return np.interp(q,a[::-1],t[::-1])

if __name__=='__main__':
    t,a,s=exp()
    print('Сигма покоя, град',s)
    for n in [3,5,7,9,11,15]:
        w,h=derivatives(a,n)
        print(n,np.nanmax(w),np.nanmin(h[t>.60]),h[-1-n//2],w[-1-n//2])
    for kw in [dict(air=False),{},dict(visc=True),dict(step=.00025),dict(m=.119),dict(m=.476),dict(stop=.3)]:
        T,Q,W,H,sol=sim(**kw)
        j=np.argmax(W); k=np.argmin(H)
        print(kw,np.round([T[-1],W[j],Q[j],T[j],H[k],Q[k],T[k],H[-1],W[-1]],6))
        if not kw:
            print('rms',np.sqrt(np.mean((np.rad2deg(sol(t[t<=T[-1]])[0])-a[t<=T[-1]])**2)))
            print('U',np.max(.4*W/np.sin(2*np.deg2rad(Q))))
            for q in [45,20,10,5,2,1]:
                print(q,crossing(t,a,q),crossing(T,Q,q))
    print('Отношение моментов',[(n,side_ratio(N=n)) for n in [30,60,90]])
