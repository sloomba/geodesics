from warnings import warn
import networkx as nx
import numpy as np
from .utils import *

class GraphProcess():

    def __init__(self, max_steps=None, seed=None, name='graph_process', **kwargs):
        self.set_max_steps(max_steps)
        self.set_seed(seed)
        self.name = str(name)

    def set_seed(self, seed=None):
        if seed is not None:
            assert(isinstance(seed, int)), 'expected seed to be an integer'
        self.seed = seed

    def get_seed(self, seed=None):
        if seed is None:
            seed = self.seed
        else:
            assert(isinstance(seed, int)), 'expected seed to be an integer'
        if seed is not None:
            np.random.seed(seed)

    def set_max_steps(self, max_steps=None):
        if max_steps is None or max_steps==float('inf'):
            warn('max_steps set to infinity i.e. simulations may take a while or not end if the graph has multiple connected components')
            self.max_steps = float('inf')
        elif max_steps == 'auto':
            warn('max_steps must be set automatically at sampling time')
            self.max_steps = None
        elif not(isinstance(max_steps, int)) or max_steps < 1:
            raise RuntimeError('max_steps must be a positive integer')
        else:
            self.max_steps = max_steps

    def get_ax(self, ax=None, axis_frame=True, axis_x=True, axis_y=True, equal=False, **kwargs):
        from matplotlib.pyplot import subplots
        if ax is None: fig, ax = subplots(**kwargs)
        if equal: ax.set_aspect('equal')
        if not axis_frame: ax.set_frame_on(False)
        if not axis_x: ax.set_xticks([])
        if not axis_y: ax.set_yticks([])
        return ax
    
    def get_adj(self, G, idx=None, laplacian=False, relabel=False):
        if laplacian:
            return nx.laplacian_matrix(G).toarray()
        if relabel:
            G = nx.convert_node_labels_to_integers(G)
        A = nx.to_dict_of_lists(G)
        if idx is None:
            idx = list(A)
        elif not isiterable(idx):
            idx = [idx]
        return A, idx
    
    def plot_process(self, S, G, accumulate=False, values=False, use_coords=False, use_index=False, as_mat=False, ax=None, ax_ratio=1, ax_kwargs=dict(), **kwargs):
        axnone = ax is None
        ax = self.get_ax(ax, **ax_kwargs)
        t, n = len(S), len(G)
        if values and not as_mat:
            raise RuntimeError('can plot with "values=True" only with "as_mat=True"')
        if as_mat:
            if use_coords:
                loc = np.argsort([G.nodes[i][use_coords] for i in G.nodes])
            else:
                loc = np.argsort(G.nodes)
            if not values:
                loc = dict(zip(G.nodes, loc))
            to_plot = np.zeros((n, t), dtype=int)
            for i in range(t):
                if values:
                    to_plot[:, i] = S[i, loc]
                elif accumulate:
                    to_plot[[loc[j] for j in S[i]], i:] = 1
                else:
                    to_plot[[loc[j] for j in S[i]], i] = 1
            ax.matshow(to_plot, **kwargs)
            ax.xaxis.set_ticks_position('bottom')
            ax.xaxis.set_label_position('bottom')
            ax.invert_yaxis()
            if ax_ratio is not None:
                ax.set_aspect(t*ax_ratio/n)
        else:
            if use_coords:
                if use_index:
                    loc = np.argsort([G.nodes[i][use_coords] for i in G.nodes])
                else:
                    loc = np.array([G.nodes[i][use_coords] for i in G.nodes])
            else:
                loc = np.argsort(G.nodes)
            loc = dict(zip(G.nodes, loc))
            for i in range(t):
                if values:
                    to_plot[:, i] = S[i, loc]
                elif accumulate and S[i]:
                    if isinstance(S[i][0], tuple):
                        for j in S[i]:
                            ax.plot([i, t], [loc[j[1]], loc[j[1]]], **kwargs)
                    else:
                        for j in S[i]:
                            ax.plot([i, t], [loc[j], loc[j]], **kwargs)
                elif i>0 and S[i]:
                    if isinstance(S[i][0], tuple):
                        for j in S[i]:
                            ax.plot([i-1, i], [loc[j[0]], loc[j[1]]], **kwargs)
                    else:
                        for j in S[i-1]:
                            for k in S[i]:
                                ax.plot([i-1, i], [loc[j], loc[k]], **kwargs)
        if axnone:
            return ax
        
    def plot_process_function(self, x, ax=None, ax_kwargs=dict(), plot_kwargs=dict(), **kwargs):
        axnone = ax is None
        if axnone:
            ax = self.get_ax(**ax_kwargs)
        ax.plot(x, self.process_function(x, **kwargs), **plot_kwargs)
        if axnone:
            return ax

class RandomWalk(GraphProcess):

    def __init__(self, name='random_walk', **kwargs):
        GraphProcess.__init__(self, name=name, **kwargs)

    def sample(self, G, idx=None, samples=1, seed=None, verbose=False):
        A, idx = self.get_adj(G, idx)
        n = len(A)
        out = []
        self.get_seed(seed)
        for s in range(samples):
            out.append(dict())
            for i in idx:
                out[s][i] = [i]
                tmp = set()
                curr = i
                iters = 0
                if verbose:
                    print('running random walk #%i from node %i'%(s+1, i))
                while iters < self.max_steps:
                    curr = np.random.choice(A[curr])
                    out[s][i].append(curr)
                    tmp.add(curr)
                    if len(tmp) == n:
                        break
                    iters += 1
        if samples == 1:
            return out[0]
        return out
    
    def first_passage_time(self, samples, target, l=1, verbose=False):
        assert(isinstance(l, int) and l>0), 'expected the order of hitting time `l` to be a positive integer'
        if not isinstance(samples, (list, tuple)):
            samples = [samples]
        num_samples = len(samples)
        out = {i: {j: np.full(num_samples, np.nan) for j in target} for i in samples[0]}
        num = {i: {j: np.zeros(num_samples, dtype=int) for j in target} for i in samples[0]}
        for i in out:
            if verbose:
                print('computing first-passage times from node %i'%i)
            for k in range(num_samples):
                for idx, val in enumerate(samples[k][i]):
                    num[i][val][k] += 1
                    if num[i][val][k] == l:
                        out[i][val][k] = idx
                    #if idx and np.isnan(out[i][val][k]):
                    #    out[i][val][k] = idx
        return out
    
    def compute_first_hitting_times_edgewise(self, G, verbose=False):
        '''Compute edgewise first hitting times in a tree `G`.'''
        import networkx as nx
        assert(nx.is_tree(G)), 'expected `G` to be a tree'
        degree = dict(G.degree)    
        G = G.to_directed()
        def send_message(from_node, to_node, G, val=1):
            if verbose:
                print('passing from %i to %i'%(from_node, to_node))
            nx.set_edge_attributes(G, {(from_node, to_node): val}, name='hitting_time')
        def read_message(from_node, to_node, G):
            try:
                return G[from_node][to_node]['hitting_time']
            except KeyError:
                return None
        def pass_message(G, queue, unreached, backward=False):
            node = queue.pop(0)
            msg = {nbr: read_message(nbr, node, G) for nbr in G.adj[node]}
            if backward:
                if not(sum([msg[i] is None for i in msg])):
                    val = sum(msg.values()) + degree[node]
                    for nbr in msg:
                        send_message(node, nbr, G, val-msg[nbr])
                        if nbr in unreached and nbr not in queue:
                            queue.append(nbr)
                    unreached.remove(node)
                else:
                    queue.append(node)

            else:
                ready = sum([msg[i] is None for i in msg]) == 1
                if ready:
                    nbr, val = None, 0
                    for i in msg:
                        if msg[i] is None:
                            nbr = i
                            val += degree[node]
                        else:
                            val += msg[i]
                    send_message(node, nbr, G, val)
                    if nbr in unreached and nbr not in queue:
                        queue.append(nbr)
                    unreached.remove(node)
                else:
                    queue.append(node)
        def init_message(G):
            queue, unreached = [], set(G.nodes)
            for node in G.nodes:
                if degree[node] == 1:
                    unreached.remove(node)
                    for nbr in G.adj[node]:
                        send_message(node, nbr, G)
                        if nbr not in queue:
                            queue.append(nbr)
            return queue, unreached
        nodes, total = init_message(G)
        while len(total)>1:
            pass_message(G, nodes, total)
        total = set(G.nodes)
        while total:
            pass_message(G, nodes, total, backward=True)
        nx.set_node_attributes(G, {node: sum([read_message(nbr, node, G) for nbr in G.adj[node]]) for node in G.nodes}, name='total_hitting_time')
        return G

    def compute_hitting_times(self, G, node, l=1, **kwargs):
        '''Compute l^th hitting times for all node pairs in a tree `G`.'''
        import networkx as nx
        G_edge = self.compute_first_hitting_times_edgewise(G, **kwargs)
        assert(isinstance(l, int) and l>0), 'expected order of the hitting time to be a positive integer'
        times = dict()
        for _, path in nx.shortest_path(G, node).items():
            for i in range(1, len(path)):
                tgt = path[i]
                if tgt not in times:
                    if (node, tgt) in G.edges:
                        times[tgt] = G_edge.edges[(node, tgt)]['hitting_time']
                    else:
                        nbr = path[i-1]
                        times[tgt] = times[nbr] + G_edge.nodes[nbr]['total_hitting_time'] - G_edge[tgt][nbr]['hitting_time'] + G.degree[nbr]
        for tgt in times:
            times[tgt] += (l-1)*(G_edge.nodes[tgt]['total_hitting_time']/G.degree[tgt] + 1)
        return times
    
    def process_function(self, x, G, node, l=1, **kwargs):
        import networkx as nx
        spl = nx.shortest_path_length(G, node)
        del spl[node]
        hit = self.compute_hitting_times(G, node, l, **kwargs)
        ell = {l: [] for l in set(spl.values())}
        for j in spl:
            ell[spl[j]].append(hit[j])
        ell = {l: np.mean(time) for l, time in ell.items()}
        return np.array([ell[i] for i in x])

class SusceptibleInfected(GraphProcess):

    def __init__(self, beta=0.5, name='susceptible_infected_or_independent_cascade', **kwargs):
        assert(0<=beta<=1), 'expected infection probability "beta" to be in [0, 1]'
        self.beta = beta
        GraphProcess.__init__(self, name=name, **kwargs)

    def sample(self, G, idx=None, samples=1, independent_cascade=True, seed=None, verbose=False):
        A, idx = self.get_adj(G, idx)
        n = len(A)
        out = []
        self.get_seed(seed)
        for s in range(samples):
            out.append(dict())
            for i in idx:
                out[s][i] = [[(i, i)]]
                tmp = {i}
                curr = {i}
                num = 1
                iters = 0
                if verbose:
                    print('running infection process #%i from node %i'%(s+1, i), end='; ')
                while iters < self.max_steps:
                    new = []
                    out[s][i].append([])
                    for j in curr:
                        infected =  [A[j][k] for k, l in enumerate(np.random.binomial(n=1, p=self.beta, size=len(A[j]))) if l and A[j][k] not in tmp]
                        new += infected
                        tmp.update(infected)
                        out[s][i][-1] += [(j, k) for k in infected]
                    if not independent_cascade: #SI process, not IC, then give previous infections a chance to re-infect
                        new +=  [j for j in curr if not all([k in tmp for k in A[j]])]
                    curr = set(new)
                    if len(tmp) == n or (independent_cascade and len(tmp) == num):
                        break
                    num = len(tmp)
                    iters += 1
                if verbose:
                    print('%i infected'%len(tmp))
        if samples == 1:
            return out[0]
        return out
    
    def process_function(self, x, independent_cascade=False):
        if independent_cascade:
            return self.beta**x
        else:
            return x/self.beta
    
    def infection_time(self, samples, target, verbose=False):
        if not isinstance(samples, (list, tuple)):
            samples = [samples]
        num_samples = len(samples)
        out = {i: {j: np.full(num_samples, np.nan) for j in target} for i in samples[0]}
        for i in out:
            if verbose:
                print('computing infection times from node %i'%i)
            for k in range(num_samples):
                for idx, curr in enumerate(samples[k][i]):
                    for val in curr:
                        if np.isnan(out[i][val[1]][k]):
                            out[i][val[1]][k] = idx
        return out
    
    def infection_state(self, samples, target, verbose=False):
        if not isinstance(samples, (list, tuple)):
            samples = [samples]
        num_samples = len(samples)
        out = {i: {j: np.zeros(num_samples, dtype=int) for j in target} for i in samples[0]}
        for i in out:
            if verbose:
                print('computing infection states from node %i'%i)
            for k in range(num_samples):
                for curr in samples[k][i]:
                    for val in curr:
                        out[i][val[1]][k] = 1
        return out
    
class OrnsteinUhlenbeck(GraphProcess):

    def __init__(self, eta=0.05, sigma=0.5, max_steps='auto', name='ornstein_uhlenbeck', **kwargs):
        assert(eta >= 0), 'expected step size to be nonnegative'
        assert(sigma >= 0), 'expected noise to be nonnegative'
        self.eta = eta
        self.sigma = sigma
        GraphProcess.__init__(self, max_steps=max_steps, name=name, **kwargs)

    def sample(self, G, samples=1, time_factor=5, seed=None, verbose=False):
        L = self.get_adj(G, laplacian=True)
        if self.max_steps is None:
            max_steps = round(time_factor/(self.eta*sorted(np.linalg.eigvalsh(L))[1]))
        else: 
            max_steps = self.max_steps
        eta, sigma = self.eta, self.sigma
        eta_sqrt = np.sqrt(eta)
        n = len(L)
        out = []
        self.get_seed(seed)
        for s in range(samples):
            out.append(np.zeros((max_steps, n)))
            out[-1][0] = np.random.normal(size=n)
            if verbose:
                print('running diffusion process #%i for %i time steps'%(s+1, max_steps))
            for iters in range(1, max_steps):
                out[-1][iters] = out[-1][iters-1] - eta*(L@out[-1][iters-1]) + sigma*eta_sqrt*np.random.normal(size=n)
        if samples == 1:
            return out[0]
        return out
    
    def correlation_matrix(self, samples, time, target, fill_na=True, verbose=False):
        if not isinstance(samples, (list, tuple)):
            samples = [samples]
        num_samples = len(samples)
        out = {i: {j: np.zeros(num_samples) for j in target} for i in target}
        target = dict(zip(target, range(len(target))))
        if verbose:
            print('computing correlation matrix')
        for k in range(num_samples):
            mat = np.corrcoef(samples[k][-time:].T)
            if fill_na:
                mat[np.isnan(mat)] = 0
            for i in out:
                for j in out[i]:
                    out[i][j][k] = mat[target[i], target[j]]
        return out

class IsingModel(GraphProcess):

    def __init__(self, beta=1, max_steps='auto', name='ising_model', **kwargs):
        assert(beta >= 0), 'expected the inverse temperature to be nonnegative'
        self.beta = beta
        GraphProcess.__init__(self, max_steps=max_steps, name=name, **kwargs)

    def sample(self, G, samples=1, time_factor=5, seed=None, verbose=False): # Glauber dynamics
        A, nodes = self.get_adj(G, relabel=True)
        n = len(nodes)
        if self.max_steps is None:
            max_steps = round(n*time_factor)
        else: 
            max_steps = self.max_steps
        beta = self.beta
        out = []
        self.get_seed(seed)
        for s in range(samples):
            out.append(np.zeros((max_steps, n)))
            out[-1][0] = 2*np.random.binomial(1, 0.5, size=n)-1
            if verbose:
                print('running Glauber dynamics #%i for %i time steps'%(s+1, max_steps))
            for iters in range(1, max_steps):
                out[-1][iters] = out[-1][iters-1]
                idx = np.random.choice(nodes)
                delE = 2*out[-1][iters][A[idx]].sum()*out[-1][iters][idx]
                if np.random.binomial(1, p=1/(1+np.exp(beta*delE))):
                    out[-1][iters][idx] *= -1
        if samples == 1:
            return out[0]
        return out
    
    def magnetization(self, samples):
        if not isinstance(samples, (list, tuple)):
            samples = [samples]
        return [sample.mean(axis=1) for sample in samples]

    def process_function(self, x):
        return np.power(np.tanh(self.beta), x)
    
    def correlation_matrix(self, samples, time, target, fill_na=True, verbose=False):
        if not isinstance(samples, (list, tuple)):
            samples = [samples]
        num_samples = len(samples)
        out = {i: {j: np.zeros(num_samples) for j in target} for i in target}
        target = dict(zip(target, range(len(target))))
        if verbose:
            print('computing correlation matrix')
        for k in range(num_samples):
            mat = np.corrcoef(samples[k][-time:].T)
            if fill_na:
                mat[np.isnan(mat)] = 0
            for i in out:
                for j in out[i]:
                    out[i][j][k] = mat[target[i], target[j]]
        return out