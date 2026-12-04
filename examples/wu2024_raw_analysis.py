"""Wu et al. 2024 公开原始数据分析（data/wu2024/，CC0，doi:10.57760/sciencedb.psych.00224）。

第一部分：按论文 PID.m 的方法求两根管的起始时刻（每个通道从自己的吸气起点算，达到最大值 20% 为起始），
并用同一试次实测的流量曲线积分出"起始时已流过的体积"，与管体积相比。
  准稳态抛物线剖面（现模型 D）预测 20% 起始时 已过体积/管体积 = 0.56；平推流 = 1.00。
第二部分：用实测流量曲线驱动管内非定常速度剖面（径向隐式求解 + 流线追踪），检验"剖面没发展完"能否解释差距。
运行：.venv/Scripts/python examples/wu2024_raw_analysis.py data/wu2024/PID_example_raw.mat
"""
import sys
import numpy as np
import scipy.io as sio


def part1(P):
    fs = P.fsample
    TS=0.2; tl=1.5
    rows=[]
    for j in range(len(P.trial)):
        x=np.asarray(P.trial[j],float); zs,zl,m=[int(v)-1 for v in P.trialinfo[j]]  # MATLAB 1 起
        mi=x[2:4,m-200:m-50].mean(1); ma=x[2:4,m:m+int(tl*fs)+1].max(1)
        out=[]
        for ch,z in ((0,zs),(1,zl)):
            c=(x[2+ch,z-500:z+int(tl*fs)+1]-mi[ch])/(ma[ch]-mi[ch]); t=np.arange(-500,int(tl*fs)+1)/fs
            i=np.nonzero(c>=TS)[0]; i=i[i>0][0] if True else None
            # 与 PID.m 相同：从头找第一次 ≥ 20%
            i=int(np.argmax(c>=TS))
            ton=t[i-1]+(TS-c[i-1])*(t[i]-t[i-1])/(c[i]-c[i-1])
            q=x[ch,z:]                          # mL/s，从该通道吸气起点开始
            V=np.concatenate([[0],np.cumsum((q[1:]+q[:-1])/2)/fs])
            Von=np.interp(ton*fs,np.arange(V.size),V)
            Q1=q[:fs+1].mean()
            out+= [ton*1e3, Von, Q1]
        rows.append(out)
    r=np.array(rows)
    Vt=np.pi*0.225**2*10   # 10 cm 短管体积 mL
    print(f"短管 10 cm、内径 4.5 mm 的体积 = {Vt:.2f} mL")
    print("试次  短管起始ms  短管已过体积mL  比值V/Vt  Q1短  | 长管起始ms 长管已过体积mL  Q1长 | SOA ms  ΔV mL  推断ΔL(平推)cm")
    for j,(ts,vs,qs,tL,vL,qL) in enumerate(r):
        print(f"{j:3d} {ts:9.1f} {vs:12.2f} {vs/Vt:8.2f} {qs:6.1f} | {tL:9.1f} {vL:12.2f} {qL:6.1f} | {tL-ts:6.1f} {vL-vs:6.2f} {(vL-vs)/(np.pi*0.225**2):6.1f}")
    print("短管 V/Vt：均值 %.2f，SD %.2f" % ((r[:,1]/Vt).mean(), (r[:,1]/Vt).std()))


def part2(P):
    fs = P.fsample
    R=2.25e-3; nu=1.5e-5; L=0.10; N=100
    r=(np.arange(N)+0.5)*R/N; dr=R/N; A=2*np.pi*r*dr
    dt=1e-4
    M=np.zeros((N,N))
    for i in range(N):
        rp=r[i]+dr/2; rm=r[i]-dr/2
        cp=nu*rp/(r[i]*dr*dr)*(2 if i==N-1 else 1); cm=nu*rm/(r[i]*dr*dr) if i>0 else 0
        M[i,i]=-(cp+cm)
        if i>0: M[i,i-1]=cm
        if i<N-1: M[i,i+1]=cp
    Ainv=np.linalg.inv(np.eye(N)-dt*M); w=Ainv@np.ones(N)
    Vt=np.pi*R*R*L
    res=[]
    for j in range(len(P.trial)):
        x=np.asarray(P.trial[j],float); z=int(P.trialinfo[j][0])-1
        q=np.clip(x[0,z:z+600],0,None)*1e-6     # m³/s，前 600 ms，负值视为 0
        tq=np.arange(q.size)/fs
        u=np.zeros(N); X=np.zeros(N); V=0; t=0; Qprev=0; ok=None; Xp=0
        while t<0.6 and ok is None:
            Q=np.interp(t,tq,q)
            v=Ainv@u; G=(v@A-Q)/(w@A); u=v-G*w          # 非定常剖面，流量 = 实测
            X+=u*dt; V+=Q*dt; t+=dt
            Xp+=Q/(np.pi*R*R)*dt                          # 平推流
            up=2*Q/(np.pi*R*R)*(1-(r/R)**2)               # 准稳态抛物线
            if Q>0:
                F=(u*A*(X>=L)).sum()/Q
                if F>=0.2: ok=V/Vt
        # 准稳态抛物线：20% 在 V = 0.559 Vt（与流量曲线无关）
        res.append(ok)
    res=np.array([v for v in res if v is not None])
    print(f"实测流量驱动的非定常剖面：20% 起始时 已过体积/管体积 = {res.mean():.2f} ± {res.std():.2f}（{res.size} 次）")
    print("对照：准稳态抛物线（现模型 D）= 0.56；平推流 = 1.00；实测 = 1.02 ± 0.20（含管前单向阀/接头体积）")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    P = sio.loadmat(sys.argv[1], squeeze_me=True, struct_as_record=False)["PID"]
    part1(P)
    part2(P)
