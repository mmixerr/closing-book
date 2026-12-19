"""Запуск: python plots.py. Вывод PNG, JSON и таблиц в results/."""
from model import *
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
out=BASE/'results'
out.mkdir(exist_ok=True)
t,a,s=exp()
w,h=derivatives(a,9)
T,Q,W,H,sol=sim()
V,B,U,C,_=sim(air=False)
Z,D,E,F,_=sim(visc=True)
t1=crossing(t,a,1)
data={}
def line(name,x,y,style=0,stride=1):
    ix=np.flatnonzero(np.isfinite(y))
    ii=np.unique(np.r_[ix[::stride],ix[-1]])
    return [name,np.round(x[ii],6).tolist(),np.round(y[ii],6).tolist(),style]
def plot(name,xlabel,ylabel,curves):
    data[name]=dict(x=xlabel,y=ylabel,curves=curves)
    fig,ax=plt.subplots(figsize=(8,5.1),layout='constrained')
    for label,x,y,style in curves:
        ax.plot(x,y,'o' if style==1 else ('o-' if style==4 else '-'),color=['#205493','#bc4530','#318160','#85488c','#cb780a'][style],ms=4 if style==1 else 3,lw=2.3,label=label)
    ax.set_xlabel(xlabel,fontsize=15)
    ax.set_ylabel(ylabel,fontsize=15)
    ax.tick_params(labelsize=12)
    ax.grid(color='#d2dae3',lw=.7)
    ax.legend(fontsize=12,framealpha=.88)
    fig.savefig(out/(name+'.png'),dpi=165)
    plt.close(fig)
time='Время, мс'
angle='Угол, °'
speed='Скорость закрывания, рад/с'
acc='Ускорение, рад/с²'
expq=line('Опыт',1000*t,a,1,3)
plot('start',time,angle,[expq])
plot('gravity',time,angle,[line('Без воздуха',1000*V,B,2,6),expq])
plot('theta',time,angle,[line('С воздухом',1000*T,Q,0,6),expq])
plot('speed',time,speed,[line('С воздухом',1000*T,W,0,4),line('Опыт, 9 кадров',1000*t,w,1,2)])
plot('acc',time,acc,[line('С воздухом',1000*T,H,0,3),line('Опыт, 9 кадров',1000*t,h,1,2)])
plot('compare',angle,speed,[line('Без воздуха',B,U,2,4),line('Инерция',Q,W,0,3),line('Инерция и вязкость',D,E,3,4)])
plot('windows',time,acc,[line(str(n)+' кадров',t[t>.60]*1000,derivatives(a,n)[1][t>.60],i) for n,i in [(5,4),(7,2),(9,0)]])
def like_camera(stop=.095,n=9):
    tt,qq,ww,hh,interp=sim(stop=stop,step=.0001)
    tc=np.arange(0,tt[-1],1/FPS)
    x=np.rad2deg(interp(tc)[0])
    _,y=derivatives(x,n)
    print('Порог',stop,'окно',n,'мин.',np.nanmin(y),'конец',y[-1-n//2])
    return tt,hh,tc,y
tt,hh,tc,y=like_camera()
plot('sampling',time,acc,[line('Модель',tt[tt>.46]*1000,hh[tt>.46],0,4),line('После обработки',tc[tc>.46]*1000,y[tc>.46],4)])
like_camera(1)
for n in (5,7,9):
    like_camera(.095,n)
    r=derivatives(a,n)[1]
    print('Опыт до 1°',n,np.nanmin(derivatives(a[a>=1],n)[1][t[a>=1]>.6]))
print('Точки при 1°',t1,'Радиус',s)
print('lambda=',3*1.2*.3*.4**2/(16*.238))
def scan(param,xx,coef,units,dep):
    vals=[]
    for v in xx:
        z,q,u,c,interp=sim(**{param:v},step=.002)
        j=u.argmax()
        peak=minimize_scalar(lambda t:-interp(t)[1],bounds=(z[max(j-1,0)],z[min(j+1,len(z)-1)]),
                             method='bounded',options={'xatol':1e-10})
        vals.append((z[-1]*1000,-peak.fun,np.rad2deg(interp(peak.x)[0])))
    vals=np.array(vals)
    print(param,vals[[0,-1]])
    np.savetxt(out/(param+'.csv'),np.c_[xx,vals],delimiter=',',header=param+',time_ms,peak_rad_s,at_angle_deg',comments='')
    return line(units,xx*coef,vals[:,dep],0)
plot('angle0','Начальный угол, °','Время до 1°, мс',[scan('theta0',np.arange(5,90,2.),1,'Расчёт',0)])
plot('mass','Масса, г','Угол максимума скорости, °',[scan('m',np.linspace(.119,.476,34),1000,'Расчёт',2)])
l=np.linspace(.25,.55,25)
b=np.linspace(.15,.45,25)
curves=[scan('L',l,100,'Меняем длину',0),scan('b',b,100,'Меняем ширину',0)]
curves[1][3]=2
plot('length','Размер, см','Время до 1°, мс',curves)
x=np.linspace(.25,2,25)
plot('sides','Отношение ширины к длине b/L','Доля вязкого момента',[line('Открытые бока / стенки',x,np.array([side_ratio(v,60) for v in x]),2)])
plot('rest','Время до старта, мс','Угол, °',[line('До отпускания',np.arange(-57,0)*1000/FPS,np.loadtxt(BASE/'frames.csv',delimiter=',',skiprows=1)[:57,-1],1)])
plot('pressure','Расстояние от оси x/X','Избыточное давление / максимум',[line('Инерционная модель',np.linspace(0,1,81),1-np.linspace(0,1,81)**2)])
np.savetxt(out/'run.csv',np.c_[t,a,w,h],delimiter=',',header='t_s,q_deg,w_rad_s,alpha_rad_s2',comments='')
np.savetxt(out/'sim.csv',np.c_[T,Q,W,H],delimiter=',',header='t_s,q_deg,w_rad_s,alpha_rad_s2',comments='')
(out/'plots.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
