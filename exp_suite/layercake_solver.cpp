// Layer-cake solver for the simplex-constrained TV projection.
// At height t a nonincreasing vector is a prefix of length k. For fixed alpha
// its Lagrangian minimizes alpha*k minus the count of p_i >= t in that prefix.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>

struct Sum {
  double value = 0, correction = 0;
  void add(double x) {
    double y = x - correction;
    double next = value + y;
    correction = (next - value) - y;
    value = next;
  }
};

struct Node {
  double sum = 0, best = -1e100;
  int end = 0;
};
struct Sweep {
  int n, leaves = 1;
  const double *p;
  const int *weights, *allowed;
  std::vector<int> order;
  std::vector<Node> tree;
  Sweep(int n, const double *p, const int *w, const int *a)
      : n(n), p(p), weights(w), allowed(a), order(n) {
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return p[i] > p[j]; });
    while (leaves < n)
      leaves *= 2;
    tree.resize(2 * leaves);
  }
  void merge(int i) {
    auto &l = tree[i * 2], &r = tree[i * 2 + 1], &out = tree[i];
    out.sum = l.sum + r.sum;
    bool left = l.best >= l.sum + r.best;
    out.best = left ? l.best : l.sum + r.best;
    out.end = left ? l.end : r.end;
  }
  double fit(double alpha, std::vector<double> &r, double &mass) {
    for (int i = 0; i < n; i++) {
      double x = -alpha * weights[i];
      tree[leaves + i] = {x, allowed[i] ? x : -1e100, i + 1};
    }
    for (int i = leaves - 1; i > 0; --i)
      merge(i);
    std::vector<double> ends(n + 1);
    Sum integral;
    for (int j = 0; j < n; j++) {
      int a = order[j], i = leaves + a;
      tree[i].sum += weights[a];
      if (allowed[a])
        tree[i].best = tree[i].sum;
      while ((i /= 2) > 0)
        merge(i);
      double dt = p[a] - (j + 1 < n ? p[order[j + 1]] : 0);
      if (dt > 0 && tree[1].best > 0) {
        ends[tree[1].end] += dt;
        integral.add(dt * tree[1].best);
      }
    }
    Sum h, m;
    for (int i = n - 1; i >= 0; --i) {
      h.add(ends[i + 1]);
      r[i] = h.value;
      m.add(h.value * weights[i]);
    }
    mass = m.value;
    return 1 - alpha - integral.value;
  }
};
extern "C" int project_witness(int n, const double *p, const int *weights,
                               const int *allowed, double *out, double *stats,
                               double *alpha) {
  Sweep sweep(n, p, weights, allowed);
  std::vector<double> high(n), low(n), cur(n);
  double total = 0, dual = 0, highMass = 0, lowMass = 0;
  // Constant vector at max(p) and zero minimize the endpoint Lagrangians.
  double mx = *std::max_element(p, p + n);
  std::fill(high.begin(), high.end(), mx);
  for (int i = 0; i < n; i++)
    highMass += weights[i] * mx;
  *alpha = 0;
  double a = 0, b = 1, da = 0, db = 0;
  for (int iter = 0; iter < 60; iter++) {
    double t = (db - da + a * (highMass - 1) - b * (lowMass - 1)) /
               (highMass - lowMass);
    if (!(t > a && t < b))
      t = (a + b) / 2;
    double mass = 0, d = sweep.fit(t, cur, mass);
    if (d > dual) {
      dual = d;
      *alpha = t;
    }
    if (mass >= 1) {
      high.swap(cur);
      highMass = mass;
      a = t;
      da = d;
    } else {
      low.swap(cur);
      lowMass = mass;
      b = t;
      db = d;
    }
    double mix = (1 - lowMass) / (highMass - lowMass);
    if (highMass == lowMass)
      mix = 1;
    Sum normalized;
    for (int i = 0; i < n; i++) {
      out[i] = mix * high[i] + (1 - mix) * low[i];
      normalized.add(weights[i] * out[i]);
    }
    Sum primal;
    for (int i = 0; i < n; i++) {
      out[i] /= normalized.value;
      primal.add(0.5 * weights[i] * std::abs(out[i] - p[i]));
    }
    total = primal.value;
    stats[0] = total;
    stats[1] = dual;
    stats[2] = iter + 1;
    if (total - dual < 2e-13)
      return 0;
  }
  return 1;
}

extern "C" int project(int n, const double *p, const int *weights,
                       const int *allowed, double *out, double *stats) {
  double alpha;
  return project_witness(n, p, weights, allowed, out, stats, &alpha);
}

// p is sorted ascending inside descending-score blocks. Prefix sums permit
// evaluating both one-sided TV sums at a constant block density.
struct Block {
  double distance;
  int first, last;
  double mass;
};
struct Endpoint {
  double beta, tv, partition, mean, variance, slope;
};
struct Interval {
  Endpoint left, right;
  double lower;
  bool operator<(const Interval &other) const { return lower > other.lower; }
};
struct Temperature {
  const double *p;
  int n;
  std::vector<double> prefix;
  std::vector<Block> blocks;
  std::vector<double> exps;
  double upper = 2, beta_hat = 0;
  int evals = 0;
  Temperature(const double *values, const double *z, int size)
      : p(values), n(size), prefix(n) {
    for (int i = 0; i < n;) {
      int j = i;
      Sum sum;
      while (j < n && z[j] == z[i]) {
        sum.add(p[j]);
        prefix[j++] = sum.value;
      }
      blocks.push_back({z[0] - z[i], i, j, sum.value});
      i = j;
    }
    exps.resize(blocks.size());
  }
  double prefix_mass(const Block &b, int end) const {
    return end == b.first ? 0 : prefix[end - 1];
  }
  Endpoint evaluate(double beta) {
    ++evals;
    Sum Z, m1;
    for (size_t j = 0; j < blocks.size(); j++) {
      auto b = blocks[j];
      double e = std::exp(-beta * b.distance);
      exps[j] = e;
      double m = e * (b.last - b.first);
      Z.add(m);
      m1.add(m * b.distance);
    }
    double mean = m1.value / Z.value;
    Sum tv, variance, slope;
    for (size_t j = 0; j < blocks.size(); j++) {
      auto b = blocks[j];
      double q = exps[j] / Z.value;
      int idx = int(std::upper_bound(p + b.first, p + b.last, q) - p);
      tv.add(b.mass - prefix_mass(b, idx) - (b.last - idx) * q);
      double centered = b.distance - mean;
      variance.add((b.last - b.first) * q * centered * centered);
      slope.add((b.last - idx) * q * centered);
    }
    if (tv.value < upper) {
      upper = tv.value;
      beta_hat = beta;
    }
    return {beta, tv.value, Z.value, mean, variance.value, slope.value};
  }
  double bound(const Endpoint &l, const Endpoint &r) const {
    const double width = r.beta - l.beta;
    double radius = std::sqrt(width * std::max(0., l.mean - r.mean));
    double lower = std::max({0., l.tv - radius / 2, r.tv - radius / 2,
                             std::min(l.tv, r.tv) - radius / 4});
    // A supporting event for TV at either endpoint has curvature >= -Var(d).
    const double range = blocks.back().distance;
    double var = range * range / 4;
    if (width * range < 40)
      var = std::min(var, std::min(l.variance, r.variance) *
                              std::exp(width * range));
    double bend = 0.5 * var * width * width;
    lower = std::max({lower, std::min(l.tv, l.tv + l.slope * width - bend),
                      std::min(r.tv, r.tv - r.slope * width - bend)});
    Sum pos, neg;
    for (auto b : blocks) {
      double qmin = std::exp(-r.beta * b.distance) / l.partition;
      double qmax = std::exp(-l.beta * b.distance) / r.partition;
      int hi = int(std::upper_bound(p + b.first, p + b.last, qmax) - p);
      int lo = int(std::lower_bound(p + b.first, p + b.last, qmin) - p);
      pos.add(b.mass - prefix_mass(b, hi) - (b.last - hi) * qmax);
      neg.add((lo - b.first) * qmin - prefix_mass(b, lo));
    }
    return std::max({lower, pos.value, neg.value}) - 5e-14;
  }
  void solve(double tol, double beta_init, double incumbent_tv, double *out) {
    // The caller evaluates this feasible witness in the original token order,
    // using the same softmax and TV reduction as its raw baseline.
    if (beta_init >= 0) {
      upper = incumbent_tv;
      beta_hat = beta_init;
      ++evals;
    }
    auto hot = evaluate(0);
    int m = blocks[0].last;
    if (m == n) {
      out[0] = out[1] = upper;
      out[2] = beta_hat;
      out[3] = 0;
      out[4] = evals;
      return;
    }
    double B = std::max(0., std::log(double(n - m) / (m * (.4 * tol))) /
                                blocks[1].distance);
    auto cold = evaluate(B);
    Sum off_top;
    for (size_t j = 1; j < blocks.size(); ++j)
      off_top.add(blocks[j].mass);
    double inf = off_top.value;
    for (int i = 0; i < m; i++)
      inf += std::max(0., p[i] - 1. / m);
    if (inf < upper) {
      upper = inf;
      beta_hat = std::numeric_limits<double>::infinity();
    }
    double tail = inf - (1 - m / cold.partition) - 5e-14;
    std::priority_queue<Interval> heap;
    heap.push({hot, cold, bound(hot, cold)});
    double lower;
    for (;;) {
      lower = std::max(0., std::min(tail, heap.top().lower));
      if (upper - lower < tol)
        break;
      auto v = heap.top();
      heap.pop();
      double beta = v.left.beta + (v.right.beta - v.left.beta) / 2;
      if (beta == v.left.beta || beta == v.right.beta)
        throw std::runtime_error("beta resolution exhausted");
      auto mid = evaluate(beta);
      heap.push({v.left, mid, bound(v.left, mid)});
      heap.push({mid, v.right, bound(mid, v.right)});
    }
    out[0] = upper;
    out[1] = std::min(lower, upper);
    out[2] = beta_hat;
    out[3] = B;
    out[4] = evals;
  }
};
extern "C" int temperature(int n, const double *p, const double *z, double tol,
                           double beta_init, double incumbent_tv, double *out) {
  try {
    Temperature(p, z, n).solve(tol, beta_init, incumbent_tv, out);
    return 0;
  } catch (const std::exception &) {
    return 1;
  }
}
