/**
 * NEAT (NeuroEvolution of Augmenting Topologies) implementation.
 * Minimal but complete: mutation, crossover, feedforward activation, serialization.
 */

let _innovationCounter = 0;
const _innovationHistory = new Map(); // key: `${inNode}-${outNode}` -> innovation number

export function resetInnovations() {
  _innovationCounter = 0;
  _innovationHistory.clear();
}

function getInnovation(inNode, outNode) {
  const key = `${inNode}-${outNode}`;
  if (_innovationHistory.has(key)) return _innovationHistory.get(key);
  const num = _innovationCounter++;
  _innovationHistory.set(key, num);
  return num;
}

export class Genome {
  constructor(inputCount, outputCount) {
    this.inputCount = inputCount;
    this.outputCount = outputCount;
    this.nodes = [];
    this.connections = [];

    if (inputCount > 0 && outputCount > 0) {
      this._initMinimal();
    }
  }

  _initMinimal() {
    // Create input nodes (id 0..inputCount-1)
    for (let i = 0; i < this.inputCount; i++) {
      this.nodes.push({ id: i, type: 'input', bias: 0 });
    }
    // Create output nodes (id inputCount..inputCount+outputCount-1)
    for (let i = 0; i < this.outputCount; i++) {
      this.nodes.push({ id: this.inputCount + i, type: 'output', bias: 0 });
    }
    // Fully connect inputs to outputs with random weights
    for (let i = 0; i < this.inputCount; i++) {
      for (let o = 0; o < this.outputCount; o++) {
        const outId = this.inputCount + o;
        this.connections.push({
          inNode: i,
          outNode: outId,
          weight: (Math.random() * 2 - 1) * 0.5,
          enabled: true,
          innovation: getInnovation(i, outId),
        });
      }
    }
  }

  get nodeCount() { return this.nodes.length; }

  /**
   * Feedforward activation — topological sort, tanh activation on hidden/output.
   * Returns array of output values in [-1, 1].
   */
  activate(inputs) {
    const nodeValues = new Map();

    // Set input values
    for (let i = 0; i < this.inputCount; i++) {
      nodeValues.set(i, inputs[i] || 0);
    }

    // Build adjacency for topological sort
    const inDegree = new Map();
    const outEdges = new Map();
    for (const node of this.nodes) {
      inDegree.set(node.id, 0);
      outEdges.set(node.id, []);
    }
    const enabledConns = this.connections.filter(c => c.enabled);
    for (const c of enabledConns) {
      inDegree.set(c.outNode, (inDegree.get(c.outNode) || 0) + 1);
      outEdges.get(c.inNode).push(c);
    }

    // Topological sort (Kahn's algorithm)
    const queue = [];
    for (const node of this.nodes) {
      if (node.type === 'input') {
        queue.push(node.id);
      }
    }
    // Also add any nodes with 0 in-degree that aren't inputs (disconnected)
    for (const node of this.nodes) {
      if (node.type !== 'input' && inDegree.get(node.id) === 0) {
        nodeValues.set(node.id, 0);
        queue.push(node.id);
      }
    }

    const ordered = [];
    const visited = new Set();
    let head = 0;
    while (head < queue.length) {
      const nid = queue[head++];
      if (visited.has(nid)) continue;
      visited.add(nid);
      ordered.push(nid);
      for (const conn of (outEdges.get(nid) || [])) {
        const newDeg = inDegree.get(conn.outNode) - 1;
        inDegree.set(conn.outNode, newDeg);
        if (newDeg <= 0) queue.push(conn.outNode);
      }
    }

    // Compute values in topological order
    const inputSums = new Map();
    for (const conn of enabledConns) {
      if (!inputSums.has(conn.outNode)) inputSums.set(conn.outNode, 0);
    }

    for (const nid of ordered) {
      if (!nodeValues.has(nid)) {
        const node = this.nodes.find(n => n.id === nid);
        const sum = (inputSums.get(nid) || 0) + (node ? node.bias : 0);
        nodeValues.set(nid, Math.tanh(sum));
      }
      for (const conn of (outEdges.get(nid) || [])) {
        const val = nodeValues.get(nid) * conn.weight;
        inputSums.set(conn.outNode, (inputSums.get(conn.outNode) || 0) + val);
      }
    }

    // Collect outputs
    const outputs = [];
    for (let i = 0; i < this.outputCount; i++) {
      const outId = this.inputCount + i;
      if (!nodeValues.has(outId)) {
        const node = this.nodes.find(n => n.id === outId);
        const sum = (inputSums.get(outId) || 0) + (node ? node.bias : 0);
        nodeValues.set(outId, Math.tanh(sum));
      }
      outputs.push(nodeValues.get(outId));
    }

    return outputs;
  }

  /**
   * Mutate this genome in place.
   */
  mutate() {
    const r = Math.random();
    if (r < 0.80) {
      this._mutateWeights();
    } else if (r < 0.85) {
      this._mutateToggleConnection();
    } else if (r < 0.95) {
      this._mutateAddConnection();
    } else {
      this._mutateAddNode();
    }
  }

  _mutateWeights() {
    for (const c of this.connections) {
      if (Math.random() < 0.9) {
        // Perturb
        c.weight += (Math.random() * 2 - 1) * 0.2;
        c.weight = Math.max(-4, Math.min(4, c.weight));
      } else {
        // Reset
        c.weight = (Math.random() * 2 - 1) * 1.0;
      }
    }
    // Mutate biases
    for (const node of this.nodes) {
      if (node.type === 'input') continue;
      if (Math.random() < 0.3) {
        node.bias += (Math.random() * 2 - 1) * 0.1;
        node.bias = Math.max(-2, Math.min(2, node.bias));
      }
    }
  }

  _mutateToggleConnection() {
    if (this.connections.length === 0) return;
    const c = this.connections[Math.floor(Math.random() * this.connections.length)];
    c.enabled = !c.enabled;
  }

  _mutateAddConnection() {
    // Pick two random non-input nodes where a connection doesn't exist
    const nonInput = this.nodes.filter(n => n.type !== 'input');
    if (nonInput.length === 0) return;

    for (let attempt = 0; attempt < 20; attempt++) {
      const fromNode = this.nodes[Math.floor(Math.random() * this.nodes.length)];
      const toNode = nonInput[Math.floor(Math.random() * nonInput.length)];
      if (fromNode.id === toNode.id) continue;
      if (fromNode.type === 'output' && toNode.type === 'output') continue;

      const exists = this.connections.some(
        c => c.inNode === fromNode.id && c.outNode === toNode.id
      );
      if (exists) continue;

      // Check for cycles (prevent recurrence)
      if (this._wouldCreateCycle(fromNode.id, toNode.id)) continue;

      this.connections.push({
        inNode: fromNode.id,
        outNode: toNode.id,
        weight: (Math.random() * 2 - 1) * 0.5,
        enabled: true,
        innovation: getInnovation(fromNode.id, toNode.id),
      });
      return;
    }
  }

  _wouldCreateCycle(fromId, toId) {
    // BFS from toId: can we reach fromId?
    const visited = new Set();
    const queue = [toId];
    while (queue.length > 0) {
      const current = queue.shift();
      if (current === fromId) return true;
      if (visited.has(current)) continue;
      visited.add(current);
      for (const c of this.connections) {
        if (c.enabled && c.inNode === current) {
          queue.push(c.outNode);
        }
      }
    }
    return false;
  }

  _mutateAddNode() {
    const enabled = this.connections.filter(c => c.enabled);
    if (enabled.length === 0) return;

    const conn = enabled[Math.floor(Math.random() * enabled.length)];
    conn.enabled = false;

    const newId = Math.max(...this.nodes.map(n => n.id)) + 1;
    this.nodes.push({ id: newId, type: 'hidden', bias: 0 });

    this.connections.push({
      inNode: conn.inNode,
      outNode: newId,
      weight: 1.0,
      enabled: true,
      innovation: getInnovation(conn.inNode, newId),
    });
    this.connections.push({
      inNode: newId,
      outNode: conn.outNode,
      weight: conn.weight,
      enabled: true,
      innovation: getInnovation(newId, conn.outNode),
    });
  }

  /**
   * Crossover: matching genes randomly from either parent,
   * excess/disjoint from fitter parent.
   */
  crossover(other) {
    const child = new Genome(0, 0);
    child.inputCount = this.inputCount;
    child.outputCount = this.outputCount;

    // Copy all nodes from this (fitter) parent
    const nodeSet = new Set();
    for (const n of this.nodes) {
      child.nodes.push({ ...n });
      nodeSet.add(n.id);
    }
    // Add any nodes from other parent that we don't have
    for (const n of other.nodes) {
      if (!nodeSet.has(n.id)) {
        child.nodes.push({ ...n });
        nodeSet.add(n.id);
      }
    }

    // Build innovation maps
    const myConns = new Map();
    for (const c of this.connections) myConns.set(c.innovation, c);
    const otherConns = new Map();
    for (const c of other.connections) otherConns.set(c.innovation, c);

    const allInnovations = new Set([...myConns.keys(), ...otherConns.keys()]);

    for (const innov of allInnovations) {
      const mine = myConns.get(innov);
      const theirs = otherConns.get(innov);

      if (mine && theirs) {
        // Matching gene — random pick
        const src = Math.random() < 0.5 ? mine : theirs;
        child.connections.push({
          inNode: src.inNode,
          outNode: src.outNode,
          weight: src.weight,
          enabled: src.enabled || (Math.random() < 0.25),
          innovation: innov,
        });
      } else if (mine) {
        // Excess/disjoint from fitter parent (this)
        child.connections.push({ ...mine });
      }
      // Disjoint/excess from less-fit parent are discarded
    }

    return child;
  }

  clone() {
    const c = new Genome(0, 0);
    c.inputCount = this.inputCount;
    c.outputCount = this.outputCount;
    c.nodes = this.nodes.map(n => ({ ...n }));
    c.connections = this.connections.map(conn => ({ ...conn }));
    return c;
  }

  toJSON() {
    return {
      inputCount: this.inputCount,
      outputCount: this.outputCount,
      nodes: this.nodes,
      connections: this.connections,
    };
  }

  static fromJSON(json) {
    const g = new Genome(0, 0);
    g.inputCount = json.inputCount;
    g.outputCount = json.outputCount;
    g.nodes = json.nodes.map(n => ({ ...n }));
    g.connections = json.connections.map(c => ({ ...c }));
    return g;
  }
}
