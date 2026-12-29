import time, random, math

def solve(instance, time_limit):
    n=instance['universe']; raw=instance['sets']; costs=[s['cost'] for s in raw]
    masks=[]
    for s in raw:
        b=0
        for x in s['items']: b|=1<<x
        masks.append(b)
    full=(1<<n)-1; start=time.monotonic(); deadline=start+max(.05,time_limit-.15)
    rng=random.Random(2819+n*7+len(raw))
    def prune(sol):
        cnt=[0]*n
        for i in sol:
            for x in raw[i]['items']:cnt[x]+=1
        alive=set(sol)
        for i in sorted(sol,key=lambda j:costs[j],reverse=True):
            if all(cnt[x]>1 for x in raw[i]['items']):
                alive.remove(i)
                for x in raw[i]['items']:cnt[x]-=1
        return list(alive)
    def fill(uncovered, excluded, alpha=1.15, noise=0.0):
        adds=[]
        while uncovered:
            bi=-1;bs=float('inf')
            for i,mask in enumerate(masks):
                if i in excluded:continue
                gain=(mask&uncovered).bit_count()
                if gain:
                    val=costs[i]/(gain**alpha)
                    if noise:val*=1.0+noise*(2*rng.random()-1)
                    if val<bs:bs=val;bi=i
            if bi<0:return None
            adds.append(bi);excluded.add(bi);uncovered &= ~masks[bi]
        return adds
    best=None;bestcost=float('inf')
    initend=start+(time_limit-.15)*.48
    while time.monotonic()<initend or best is None:
        alpha=rng.choice((1.0,1.08,1.12,1.18,1.23,1.28))
        noise=rng.choice((.015,.04,.07,.11,.16,.22))
        sol=fill(full,set(),alpha,noise)
        if sol:
            sol=prune(sol);c=sum(costs[i] for i in sol)
            if c<bestcost:best,bestcost=sol,c
        if time.monotonic()>=initend and best is not None:break
    current=best[:];curcost=bestcost;iteration=0
    while time.monotonic()<deadline:
        iteration+=1;size=len(current);k=min(rng.choice((2,3,3,4,5,7,9,12,16,22)),size)
        if rng.random()<.9:
            cnt=[0]*n
            for i in current:
                for x in raw[i]['items']:cnt[x]+=1
            quality=[]
            for i in current:
                unique=sum(1 for x in raw[i]['items'] if cnt[x]==1)
                quality.append((costs[i]/max(1,unique),i))
            quality.sort(reverse=True)
            pool=[i for _,i in quality[:max(k,min(size,2*k+5))]]
            dropped=set(rng.sample(pool,k))
        else:dropped=set(rng.sample(current,k))
        kept=[i for i in current if i not in dropped]
        covered=0;excluded=set(kept)
        for i in kept:covered|=masks[i]
        adds=fill(full&~covered,excluded,rng.choice((1.0,1.1,1.2,1.3)),rng.choice((0,.02,.05,.09,.14,.22)))
        if adds is None:continue
        cand=prune(kept+adds);c=sum(costs[i] for i in cand)
        if c<bestcost:best,bestcost=cand,c
        if c<=curcost:current,curcost=cand,c
        else:
            temp=28*(1-(time.monotonic()-start)/max(.01,deadline-start))+3
            if rng.random()<math.exp(-(c-curcost)/temp):current,curcost=cand,c
        if iteration%60==0:current,curcost=best[:],bestcost
    # Greedy one-for-one replacement: any new set covering the dropped set's
    # still-private elements can replace it without needing a repair.
    changed=True
    while changed:
        changed=False
        cnt=[0]*n
        for i in best:
            for x in raw[i]['items']:cnt[x]+=1
        chosen=set(best)
        for drop in sorted(best,key=lambda i:costs[i],reverse=True):
            missing=0
            for x in raw[drop]['items']:
                if cnt[x]==1:missing|=1<<x
            if not missing:continue
            candidx=-1; cc=costs[drop]
            for j,b in enumerate(masks):
                if j not in chosen and costs[j]<cc and (b&missing)==missing:
                    cc=costs[j];candidx=j
            if candidx>=0:
                best=[j for j in best if j!=drop]+[candidx]
                best=prune(best);bestcost=sum(costs[j] for j in best)
                changed=True;break
    return best
