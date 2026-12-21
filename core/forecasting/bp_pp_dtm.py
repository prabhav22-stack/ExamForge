"""Block-partitioned power-prior Dirichlet tree."""
import numpy as np
from scipy.special import digamma, gammaln, softmax
from scipy.optimize import minimize_scalar
from core.classification.syllabus_review import taxonomy


class Tree:
    def __init__(self, root):
        subjects, units, self.leaves = taxonomy(root)
        self.ids = {l:[r[l+"_id"] for r in rows] for l,rows in
                    zip(("subject","unit","subtopic"),(subjects,units,self.leaves))}
        self.subject = np.array([r["subject_id"] for r in self.leaves])
        self.unit = np.array([r["unit_id"] for r in self.leaves])
        self.ca = self.subject=="CURRENT_AFFAIRS"
        self.ma = self.subject=="MENTAL_ABILITY"
        self.groups = {}
        for level, labels in (("subject",self.subject),("unit",self.unit)):
            self.groups[level] = [np.flatnonzero(labels==k) for k in self.ids[level]]
        ca_buckets = [
            ("CA_NATIONAL_SCHEMES","CA_APPOINTMENTS_PERSONS","CA_BOOKS_DAYS_MISC"),
            ("CA_SUMMITS_INTL","CA_INDICES_REPORTS"), ("CA_BIHAR_STATE",),
            ("CA_BUDGET_SURVEY",), ("CA_SCI_SPACE_DEFENCE","CA_ENV_CONSERVATION"),
            ("CA_AWARDS_SPORTS",),
        ]
        self.ca_groups = [np.flatnonzero(np.isin(self.unit,keys)) for keys in ca_buckets]
        assert np.array_equal(np.sort(np.concatenate(self.ca_groups)), np.flatnonzero(self.ca))
        self.static = [g for g in self.groups["subject"] if not (self.ca|self.ma)[g[0]]]
        self.nodes = [[(None,self.static)],[],[]]
        for group in self.static:
            units = [g for g in self.groups["unit"] if g[0] in group]
            self.nodes[1].append((group[0],units))
            for u in units:
                self.nodes[2].append((u[0],[np.array([i]) for i in u]))

    def aggregate(self, counts):
        return {**{l:np.stack([counts[...,g].sum(-1) for g in groups],axis=-1)
                   for l,groups in self.groups.items()}, "subtopic":counts}


def shrink(totals, minimum=0.):
    k, n = len(totals), totals.sum()
    p = totals/max(n,1.)
    den = (n-1)*np.sum((p-1/k)**2)
    lam = 1. if k<=1 or n<=1 or den<=1e-12 else np.clip((1-p@p)/den,minimum,1.)
    mu = np.maximum(lam/k+(1-lam)*p,1e-6)
    return mu/mu.sum()


def weights(counts, cycles, a0=.5, c=1.65, rho_mode="empirical"):
    shares = counts / np.maximum(1,counts.sum(1,keepdims=True))
    shares = np.where(shares==0,1e-4,shares)
    shares /= shares.sum(1,keepdims=True)
    center = np.median(shares,axis=0)
    ratio = np.log(shares/center)
    distance = np.linalg.norm(ratio-ratio.mean(1,keepdims=True),axis=1)
    scale = max(.05,1.4826*np.median(distance))
    w = np.where(cycles<68,a0,np.where(cycles==68,.85,1.))
    if len(w)>=3:
        w *= np.minimum(1.,c*scale/np.maximum(distance,1e-12))
    rho = None
    if (cycles==70).sum()==2:
        means = np.stack([shares[cycles==i].mean(0) for i in np.unique(cycles)])
        between = means.var(0).sum()
        within = shares[cycles==70].var(0,ddof=1).sum()
        rho = .5 if rho_mode=="fixed" else np.clip(between/max(between+within,1e-12),.25,.75)
        w[cycles==70] /= 1+rho
    anchor = shares[cycles == 69].mean(0) if 69 in cycles else None
    return w, rho, anchor


def concentration(nodes, w, shape=2., rate=.05):
    """Pool siblings at a depth. Weights multiply log likelihood outside gamma terms."""
    if shape<1 or rate<=0:
        raise ValueError("Invalid gamma hyperprior")
    y = np.hstack([x for x,mu in nodes])
    mu = np.concatenate([mu for x,mu in nodes])
    totals = np.stack([x.sum(1) for x,mu in nodes],axis=1)
    def likelihood(k):
        cells = gammaln(y+k*mu)-gammaln(k*mu)
        parents = gammaln(totals+k)-gammaln(k)
        return w@(cells.sum(1)-parents.sum(1))+(shape-1)*np.log(k)-rate*k
    k = 20.
    value = likelihood(k)
    for _ in range(200):
        num = w@((digamma(y+k*mu)-digamma(k*mu))@mu)
        den = w@(digamma(totals+k)-digamma(k)).sum(1)
        nxt = np.clip((k*num+shape-1)/(den+rate),.5,500.)
        updated = likelihood(nxt)
        if not np.isfinite(updated) or updated < value-1e-9:
            break
        if abs(nxt-k)<1e-6*max(1,k):
            return float(nxt)
        k, value = nxt, updated
    fit = minimize_scalar(lambda z:-likelihood(z),bounds=(.5,500.),method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        raise ArithmeticError("Invalid concentration")
    return float(fit.x)


def simulate(tree, history, cycles, rng, size=50000, shock=.12, shape=2., rate=.05,
             pooling="depth", **kwargs):
    if not 0<=shock<=1:
        raise ValueError("Invalid shock probability")
    if pooling not in ("depth", "global"):
        raise ValueError("Unknown concentration pooling method")
    gs = np.stack([history[:,g].sum(1) for g in tree.static],axis=1)
    w, rho, anchor = weights(gs,np.asarray(cycles),**kwargs)
    def moments(x):
        mean = np.average(x,weights=w)
        return mean,np.average((x-mean)**2,weights=w)
    ma = history[:,tree.ma].sum(1)
    mean,var = moments(ma)
    support = np.arange(8,13)
    mental_probs = softmax(-.5*(support-mean)**2/max(.75**2,var))
    mental = rng.choice(support, size, p=mental_probs)
    expected_ma = support @ mental_probs
    p, variance = moments(history[:,tree.ca].sum(1)/(150-ma))
    p = np.clip(p,.001,.999)
    n = 150-mean
    # Invert beta-binomial variance, enforcing the floor at the smallest exposure.
    ratio = max(n*variance/(p*(1-p)),3.5**2/(138*p*(1-p)))
    strength = np.clip((n-ratio)/max(1e-8,ratio-1),.001,1e6)
    strength = min(strength,137/max(1e-8,3.5**2/(138*p*(1-p))-1)-1)
    ca = rng.binomial(150-mental,rng.beta(p*strength,(1-p)*strength,size))
    expected_ca = (150-expected_ma)*p
    flags = rng.random(size) < (shock if anchor is not None else 0)
    output = np.zeros((size,len(tree.leaves)),np.int16)
    # Integrate over the hierarchy to give equal expected counts equal rank.
    expected = np.zeros(len(tree.leaves))
    mental_groups = [g for g in tree.groups["unit"] if tree.ma[g[0]]]
    for groups,budget,total in ((mental_groups,mental,expected_ma),(tree.ca_groups,ca,expected_ca)):
        totals = np.array([w@history[:,g].sum(1) for g in groups])
        shares = shrink(totals,.5)
        allocation = rng.multinomial(budget,shares)
        for j,g in enumerate(groups):
            within = shrink(w@history[:,g],.5)
            output[:,g] = rng.multinomial(allocation[:,j],within)
            expected[g] = total*shares[j]*within
    parents = {None:150-mental-ca}
    parent_means = {None:150-expected_ma-expected_ca}
    concentrations = []
    by_depth = []
    for level in tree.nodes:
        nodes = []
        for _,groups in level:
            x = np.column_stack([history[:,g].sum(1) for g in groups])
            nodes.append((x,shrink(w@x)))
        by_depth.append(nodes)
    if pooling == "global":
        shared = concentration([node for nodes in by_depth for node in nodes],w,shape,rate)
    for depth,(level,nodes) in enumerate(zip(tree.nodes,by_depth)):
        k = shared if pooling == "global" else concentration(nodes,w,shape,rate)
        concentrations.append(k)
        next_level = {}
        next_means = {}
        for (key,groups),(_,mu) in zip(level,nodes):
            alpha = k*mu
            if depth==0 and anchor is not None:
                alpha = np.where(flags[:,None],k*(mu+anchor)/2,alpha)
                mu = (1-shock)*mu + shock*(mu+anchor)/2
            gamma = rng.gamma(alpha,size=(size,len(mu)))
            prob = gamma/np.maximum(gamma.sum(1,keepdims=True),1e-300)
            allocated = rng.multinomial(parents[key],prob)
            for j,g in enumerate(groups):
                child_mean = parent_means[key]*mu[j]
                if depth==2:
                    output[:,g[0]] = allocated[:,j]
                    expected[g[0]] = child_mean
                else:
                    next_level[g[0]] = allocated[:,j]
                    next_means[g[0]] = child_mean
        parents = next_level
        parent_means = next_means
    assert (output.sum(1)==150).all() and output.min()>=0
    return output,flags,dict(weights=w.tolist(),rho=rho,kappa=concentrations,
                             expected=expected.tolist(), anchor=69 if anchor is not None else None)



def ensemble(tree, datasets, cycles, seed, draws, **settings):
    if draws%len(datasets):
        raise ValueError("Draw count must divide evenly across imputations")
    samples, flags, fits = [], [], []
    for i, data in enumerate(datasets):
        rng = np.random.default_rng([seed,i])
        n, shock, fit = simulate(tree,data,cycles,rng,draws//len(datasets),**settings)
        samples.append(n)
        flags.append(shock)
        fits.append(fit)
    return np.vstack(samples), np.concatenate(flags), fits
