import time, random, math

def solve(instance, time_limit):
    n = instance['universe']; sets = instance['sets']; m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]; items = [s['items'] for s in sets]
    masks=[]; by_element=[[] for _ in range(n)]
    for i,s in enumerate(sets):
        x=0
        for e in s['items']:
            x |= 1<<e; by_element[e].append(i)
        masks.append(x)
    # Approximate inverse-frequency weights help the greedy builder prioritize
    # elements with fewer available covering sets.
    ordered=sorted(range(n),key=lambda e:len(by_element[e]))
    buckets=[]
    for b in range(6):
        es=ordered[b*n//6:(b+1)*n//6]; bm=0
        for e in es:bm|=1<<e
        buckets.append((bm,sum(len(by_element[e]) for e in es)/max(1,len(es)),len(es)))
    weight_groups={}
    for beta in (.4,.7,1.0):
        raw=[freq**(-beta) for _,freq,_ in buckets]
        norm=sum(w*count for w,(_,_,count) in zip(raw,buckets))/n
        weight_groups[beta]=[(bm,w/norm) for (bm,_,_),w in zip(buckets,raw)]
    def get_gain(mask,remaining,beta):
        if beta==0:return (mask&remaining).bit_count()
        return sum(w*(mask&remaining&bm).bit_count() for bm,w in weight_groups[beta])

    deadline=time.monotonic()+max(.08,time_limit*.95)
    rng=random.Random(90210)
    best=None; bestcost=float('inf'); archive=[]

    def prune(sel):
        sel=list(set(sel)); cnt=[0]*n
        for i in sel:
            for e in items[i]: cnt[e]+=1
        for i in sorted(sel,key=lambda i:costs[i],reverse=True):
            if all(cnt[e]>1 for e in items[i]):
                for e in items[i]: cnt[e]-=1
                sel.remove(i)
        return sel

    def greedy(alpha=1.,noise=0.,seed=0,beta=0):
        rr=random.Random(seed); covered=0; chosen=[]; remaining=set(range(m))
        while covered != full:
            uncovered=full^covered; bi=-1; br=float('inf')
            for i in remaining:
                gain=get_gain(masks[i],uncovered,beta)
                if gain:
                    r=costs[i]/(gain**alpha)
                    if noise:r*=1+rr.uniform(-noise,noise)
                    if r<br: br,bi=r,i
            if bi<0:break
            chosen.append(bi); remaining.remove(bi); covered|=masks[bi]
        return prune(chosen)

    def rebuild(keep,alpha,noise,beta=0):
        chosen=list(keep); covered=0
        for i in chosen:covered|=masks[i]
        remaining=full^covered
        while remaining:
            bi=-1;br=float('inf')
            for i in range(m):
                gain=get_gain(masks[i],remaining,beta)
                if gain:
                    r=costs[i]/(gain**alpha)
                    if noise:r*=1+rng.uniform(-noise,noise)
                    if r<br:br,bi=r,i
            if bi<0:return None
            chosen.append(bi);remaining&=~masks[bi]
        return prune(chosen)

    def costof(sol):return sum(costs[i] for i in sol)
    def add_archive(sol,c):
        nonlocal best,bestcost,archive
        if c<bestcost:best,bestcost=sol[:],c
        key=frozenset(sol)
        if any(frozenset(x)==key for _,x in archive):return
        archive.append((c,sol[:]))
        archive.sort(key=lambda q:q[0]); archive=archive[:8]

    params=[(1.,0,0),(.9,0,0),(.8,0,0),(.7,0,0),(1.1,0,0),
            (1.,.03,0),(.9,.06,0),(1.1,.06,0),(.8,.06,0),(1.,.15,0),
            (1.1,0,.4),(1.2,0,.4),(1.2,.06,.7),(1.3,.08,.4),(1.2,.12,1.)]
    for k,(a,z,beta) in enumerate(params):
        if time.monotonic()>=deadline:break
        sol=greedy(a,z,12345+k,beta);add_archive(sol,costof(sol))
    if best is None:return []

    def pair_exchange(sel,maxround=3):
        sel=list(sel)
        for _ in range(maxround):
            chosen=set(sel);cnt=[0]*n
            for i in sel:
                for e in items[i]:cnt[e]+=1
            save=0;pair=None;rep=None;L=len(sel)
            for ai in range(L):
                a=sel[ai];ma=masks[a]
                for bi in range(ai+1,L):
                    b=sel[bi];mb=masks[b];pc=costs[a]+costs[b]
                    if pc<=save:continue
                    deficit=0
                    for e in items[a]:
                        if cnt[e]==(2 if (mb>>e)&1 else 1):deficit|=1<<e
                    for e in items[b]:
                        if not (ma>>e)&1 and cnt[e]==1:deficit|=1<<e
                    if not deficit:save=pc;pair=(a,b);rep=-1;continue
                    rare=None;rl=10**9
                    for e in items[a]+items[b]:
                        if (deficit>>e)&1 and len(by_element[e])<rl:rare=e;rl=len(by_element[e])
                    for j in by_element[rare]:
                        if j in chosen or costs[j]>=pc-save:continue
                        if masks[j]&deficit==deficit:
                            save=pc-costs[j];pair=(a,b);rep=j
            if pair is None:break
            sel.remove(pair[0]);sel.remove(pair[1])
            if rep>=0:sel.append(rep)
            sel=prune(sel)
        return sel

    def one_to_two(sel,maxround=10):
        sel=list(sel)
        for _ in range(maxround):
            if time.monotonic()>deadline-.015:break
            chosen=set(sel);cnt=[0]*n
            for i in sel:
                for e in items[i]:cnt[e]+=1
            save=0;old=None;replacement=None
            for i in sel:
                deficit=0; rare=None;rl=10**9
                for e in items[i]:
                    if cnt[e]==1:
                        deficit|=1<<e
                        if len(by_element[e])<rl:rare=e;rl=len(by_element[e])
                if not deficit:continue
                ci=costs[i]
                for x in by_element[rare]:
                    if x in chosen or costs[x]>=ci:continue
                    rem=deficit & ~masks[x]
                    if not rem:
                        if ci-costs[x]>save:save=ci-costs[x];old=i;replacement=(x,)
                        continue
                    ritem=None;rlen=10**9
                    for e in items[i]:
                        if (rem>>e)&1 and len(by_element[e])<rlen:ritem=e;rlen=len(by_element[e])
                    for y in by_element[ritem]:
                        if y==x or y in chosen or costs[x]+costs[y]>=ci:continue
                        if masks[y]&rem==rem:
                            saving=ci-costs[x]-costs[y]
                            if saving>save:save=saving;old=i;replacement=(x,y)
            if old is None:break
            sel.remove(old);sel.extend(replacement);sel=prune(sel)
        return sel

    current=best[:];curcost=bestcost
    while time.monotonic()<deadline-.20:
        if rng.random()<.34:
            weights=[1.0/(1+i*.45) for i in range(len(archive))]
            ix=rng.choices(range(len(archive)),weights)[0]
            curcost,current=archive[ix][0],archive[ix][1][:]
        sel=current[:]
        k=rng.choices([1,2,3,4,5,7,10,14],[16,22,18,15,11,8,6,4])[0]
        if k>=len(sel):k=max(1,len(sel)//3)
        mode=rng.random()
        if mode<.38:removed=set(rng.sample(sel,min(k,len(sel))))
        elif mode<.68:
            removed=set(i for _,i in sorted((costs[i]/max(1,len(items[i]))+rng.random()*2,i) for i in sel)[:k])
        elif mode<.84:
            cover=0
            for i in sel:cover|=masks[i]
            vals=[]
            for i in sel:
                gain=(masks[i]&~(cover&~masks[i])).bit_count()
                vals.append((gain/max(1,costs[i])+rng.random()*.02,i))
            removed=set(i for _,i in sorted(vals)[:k])
        else:
            seed=max(sel,key=lambda i:costs[i]/max(1,len(items[i]))+rng.random()*3)
            removed={seed};pool=[i for i in sel if i!=seed]
            removed.update(rng.sample(pool,min(k-1,len(pool))))
        keep=[i for i in sel if i not in removed]
        beta=rng.choice([0,0,.4,.7,1.])
        cand=rebuild(keep,rng.choice([.75,.85,.95,1.,1.1,1.2]),rng.choice([0,.03,.08,.15]),beta)
        if cand is None:continue
        cc=costof(cand);add_archive(cand,cc)
        temp=max(1.,12.*(1.-min(1.,(time.monotonic()-(deadline-.90))/.90)))
        if cc<=curcost or rng.random()<math.exp(min(0.,(curcost-cc)/temp)):
            current,curcost=cand,cc
    best=pair_exchange(best)
    best=one_to_two(best)
    best=pair_exchange(best)
    return best
