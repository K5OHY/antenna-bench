import os, subprocess, numpy as np, tempfile
FT=0.3048
R_WIRE=0.406e-3          # 20 AWG
SIG_CU=5.8e7
GROUNDS={'sand':(10,0.002),'average':(13,0.005),'sea':(81,5.0)}
def seg(a,b,f_max=29.7):
    L=np.linalg.norm(np.subtract(b,a)); lam=300/f_max
    return max(3,int(np.ceil(L/(lam/20))))
def geom(h_bot=3.25*FT, base=62*FT, apex=34*FT, feed='corner', shield=True, coax_len=50*FT, choke=None):
    A=(0,0,h_bot); B=(base,0,h_bot); C=(base/2,0,apex)
    W=[]; tag=1
    g=0.15   # feed gap wire length
    if feed=='corner':
        # feed gap at corner A: between bottom wire (cold) and sloping wire (hot)
        # small gap wire along the slope direction
        u=np.subtract(C,A); u=u/np.linalg.norm(u); Ag=tuple(np.add(A,u*g))
        W.append(('feed',A,Ag)); W.append(('slopeL',Ag,C)); W.append(('slopeR',C,B)); W.append(('bottom',B,A)); cold=A
    elif feed=='bottom_center':
        M1=(base/2-g/2,0,h_bot); M2=(base/2+g/2,0,h_bot)
        W.append(('feed',M1,M2)); W.append(('b2',M2,B)); W.append(('slopeR',B,C)); W.append(('slopeL',C,A)); W.append(('b1',A,M1)); cold=M1
    elif feed=='quarter_side':
        # feed on left slope 1/4 wavelength-ish: fraction of the way from A to C (vertical polarization on 40m)
        fr=0.5
        P=tuple(np.add(A,np.multiply(np.subtract(C,A),fr))); u=np.subtract(C,A); u=u/np.linalg.norm(u); Pg=tuple(np.add(P,u*g))
        W.append(('feed',P,Pg)); W.append(('s1',Pg,C)); W.append(('slopeR',C,B)); W.append(('bottom',B,A)); W.append(('s0',A,P)); cold=P
    lines=[]; tags={}
    for i,(n,a,b) in enumerate(W,1):
        ns=1 if n=='feed' else seg(a,b)
        lines.append(f"GW {i} {ns} {a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f} {R_WIRE}"); tags[n]=i
    nt=len(W)
    if shield:
        # coax shield bonded to cold side, down the stake to 0.15 m, then away (-y) to the house
        z0=0.15
        p1=cold; p2=(cold[0],cold[1],cold[2]-0.3); p3=(cold[0],cold[1],z0); p4=(cold[0],-(coax_len-(cold[2]-z0)),z0)
        lines.append(f"GW {nt+1} 1 {p1[0]:.4f} {p1[1]:.4f} {p1[2]:.4f} {p2[0]:.4f} {p2[1]:.4f} {p2[2]:.4f} 0.003")
        lines.append(f"GW {nt+2} 3 {p2[0]:.4f} {p2[1]:.4f} {p2[2]:.4f} {p3[0]:.4f} {p3[1]:.4f} {p3[2]:.4f} 0.003")
        lines.append(f"GW {nt+3} {seg(p3,p4)} {p3[0]:.4f} {p3[1]:.4f} {p3[2]:.4f} {p4[0]:.4f} {p4[1]:.4f} {p4[2]:.4f} 0.003")
        tags['choke']=nt+1; tags['shield']=nt+2
    return lines,tags
def run(freq, ground='sand', pattern=None, choke=None, **g):
    G,tags=geom(**g)
    D=["CM delta","CE"]+G+["GE 1",f"LD 5 0 0 0 {SIG_CU:.3e}"]
    if choke is not None and 'choke' in tags: D.append(f"LD 4 {tags['choke']} 1 1 {choke} 0")
    e,s=GROUNDS[ground]; D.append(f"GN 2 0 0 0 {e} {s}")
    D+=[f"EX 0 {tags['feed']} 1 0 1 0",f"FR 0 1 0 0 {freq} 0"]
    D.append("RP 0 46 72 1000 0 0 2 5 0 0" if pattern=='full' else (pattern or "XQ")); D.append("EN")
    d=tempfile.mkdtemp(); open(f"{d}/a.nec","w").write("\n".join(D)+"\n")
    subprocess.run([os.environ.get("NEC2C","nec2c"),"-i",f"{d}/a.nec","-o",f"{d}/a.out"],check=True,capture_output=True)
    t=open(f"{d}/a.out").read(); r=parse(t); r['deck']="\n".join(D); r['tags']=tags; return r
def parse(t):
    r={}
    p=t[t.find("ANTENNA INPUT"):].split("\n")[3].split()
    r['Z']=complex(float(p[6]),float(p[7])); r['Pin']=float(p[10])
    i=t.find("STRUCTURE LOSS"); r['Ploss']=float(t[i:].split("=")[1].split()[0])
    cur=[]
    for ln in t[t.find("CURRENTS AND LOCATION"):].split("\n")[6:]:
        q=ln.split()
        if len(q)<10: break
        try: cur.append([int(q[0]),int(q[1])]+[float(x) for x in q[2:8]])
        except: break
    r['cur']=np.array(cur)
    pats=[]; i=t.find("RADIATION PATTERNS")
    if i>=0:
        for ln in t[i:].split("\n")[5:]:
            q=ln.split()
            if len(q)<5: break
            try: pats.append([float(x) for x in q[:5]])
            except: break
        r['pat']=np.array(pats)
    return r
def hemi(p):
    th=np.radians(p[:,0]); g=10**(p[:,4]/10); w=np.sin(th)*np.radians(2)*np.radians(5); w[p[:,0]==90]*=0.5
    return (g*w).sum()/(4*np.pi)
def gat(p,el,ph):
    s=p[p[:,1]==ph]; o=np.argsort(s[:,0]); return float(np.interp(90-el,s[o,0],s[o,4]))
def best(p):
    i=p[:,4].argmax(); return p[i,4],90-p[i,0],p[i,1]
def gmax_el(p,el):
    return max(gat(p,el,ph) for ph in np.unique(p[:,1]))
