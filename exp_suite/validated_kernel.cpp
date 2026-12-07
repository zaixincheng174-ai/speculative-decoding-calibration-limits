// Finite input range and IEEE binary64, round-to-nearest, no fast-math.
// Fixed-point (2^-62) target boxes and exact integer projection witnesses.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <vector>
using U = uint64_t;
using I = int64_t;
using Wide = __uint128_t;
constexpr U S = U(1) << 62, DEN = U(1) << 32;
void split(Wide x, U *dst) {
  dst[0] = U(x >> 64);
  dst[1] = U(x);
}
extern "C" int floor_bounds(int n, const U *hi, const int *w, const int *adm,
                            const U *primal, U a, U den, U *output) {
  if (n <= 0 || !den || den > DEN || a > den || !adm[n - 1])
    return 1;
  int leaves = 1;
  while (leaves < n)
    leaves *= 2;
  std::vector<I> total(2 * leaves),
      best(2 * leaves, std::numeric_limits<I>::min() / 2);
  auto merge = [&](int j) {
    total[j] = total[2 * j] + total[2 * j + 1];
    best[j] = std::max(best[2 * j], total[2 * j] + best[2 * j + 1]);
  };
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](int i, int j) { return hi[i] > hi[j]; });
  U mass = 0;
  for (int i = 0; i < n; i++) {
    if (w[i] < 1 || (i && (primal[i] > primal[i - 1] ||
                           (!adm[i - 1] && primal[i] != primal[i - 1]))))
      return 2;
    mass += U(w[i]) * primal[i];
    total[leaves + i] = -I(a) * w[i];
    if (adm[i])
      best[leaves + i] = total[leaves + i];
  }
  if (!mass)
    return 3;
  for (int j = leaves - 1; j > 0; --j)
    merge(j);
  Wide integral = 0, cost = 0;
  for (int j = 0; j < n; j++) {
    int i = order[j], k = leaves + i;
    total[k] += I(den) * w[i];
    if (adm[i])
      best[k] = total[k];
    while ((k /= 2) > 0)
      merge(k);
    U dt = hi[i] - (j + 1 == n ? 0 : hi[order[j + 1]]);
    if (best[1] > 0)
      integral += Wide(dt) * U(best[1]);
    Wide x = Wide(hi[j]) * mass, y = Wide(primal[j]) * S;
    if (x > y)
      cost += (x - y) * U(w[j]);
  }
  Wide intercept = Wide(den - a) * S;
  split(intercept > integral ? intercept - integral : 0, output);
  split(cost, output + 2);
  output[4] = mass;
  return 0;
}

namespace {
constexpr double INF = std::numeric_limits<double>::infinity();
double down(double x) { return std::nextafter(x, -INF); }
double up(double x) { return std::nextafter(x, INF); }
double lower_mass(U v) {
  return std::max(0., down(std::ldexp(double(v), -62)));
}
double upper_mass(U v) { return up(std::ldexp(double(v), -62)); }
struct Block {
  int l, h;
  double d;
};
struct Point {
  double beta, zlo, zhi, mlo, mhi, lo, hi, off;
  std::vector<double> el, eh;
};
using Ptr = std::shared_ptr<Point>;
struct Interval {
  Ptr a, b;
  double lb;
  bool operator<(const Interval &o) const { return lb > o.lb; }
};

struct Solver {
  const U *pl, *ph;
  const double *tablo, *tabhi;
  std::vector<Block> groups;
  std::vector<U> prelo, prehi;
  double ub = 2, beta = 0, tol;
  int evaluations = 0;
  Solver(int n, const U *l, const U *h, const double *d, const double *tl,
         const double *th, double t)
      : pl(l), ph(h), tablo(tl), tabhi(th), prelo(n), prehi(n), tol(t) {
    for (int i = 0; i < n;) {
      int j = i;
      U a = 0, b = 0;
      while (j < n && d[j] == d[i]) {
        a += pl[j];
        b += ph[j];
        prelo[j] = a;
        prehi[j] = b;
        ++j;
      }
      groups.push_back({i, j, d[i]});
      i = j;
    }
  }
  // Table brackets exp(-j/64). The residual y is exact (Sterbenz).
  // For y <= 1/64, degree-7 Taylor has remainder <= y^8/8! < 1e-19.
  // Each Horner level has absolute error < 4u + previous_error/64,
  // u=2^-53. The 2^-48 additive pad dominates both errors.
  double eneg(double x, bool upper) const {
    if (x <= 0)
      return 1.;
    if (x >= 128.)
      return upper ? 0x1p-180 : 0.;
    int j = int(x * 64.);
    double y = x - j / 64., v = 1.;
    for (int k = 7; k; k--)
      v = 1. - y * v / k;
    return upper ? std::min(1., up(tabhi[j] * (v + 0x1p-48)))
                 : std::max(0., down(tablo[j] * (v - 0x1p-48)));
  }
  static U threshold(double q) {
    return U(std::ldexp(std::clamp(q, 0., 1.), 62));
  }
  static U pref(const std::vector<U> &a, const Block &b, int idx) {
    return idx == b.l ? 0 : a[idx - 1];
  }
  double excess(const Block &b, double q, bool upper) const {
    const U *vals = upper ? ph : pl;
    const auto &prefv = upper ? prehi : prelo;
    int j = int(std::upper_bound(vals + b.l, vals + b.h, threshold(q)) - vals);
    U tail = prefv[b.h - 1] - pref(prefv, b, j);
    return upper ? std::max(0., up(upper_mass(tail) - down((b.h - j) * q)))
                 : std::max(0., down(lower_mass(tail) - up((b.h - j) * q)));
  }
  double deficit(const Block &b, double q) const {
    int j = int(std::lower_bound(ph + b.l, ph + b.h, threshold(q)) - ph);
    return std::max(0.,
                    down(down((j - b.l) * q) - upper_mass(pref(prehi, b, j))));
  }
  Ptr point(double beta0) {
    ++evaluations;
    auto p = std::make_shared<Point>();
    p->beta = beta0;
    double zl = 0, zh = 0, ml = 0, mh = 0, off = 0;
    for (auto b : groups) {
      int w = b.h - b.l;
      double x = b.d * beta0;
      double l = eneg(up(x), false), h = eneg(down(x), true);
      if (b.d == 0 || beta0 == 0)
        l = h = 1;
      p->el.push_back(l);
      p->eh.push_back(h);
      double wl = std::max(0., down(w * l)), wh = up(w * h);
      zl = down(zl + wl);
      zh = up(zh + wh);
      ml = down(ml + down(wl * b.d));
      mh = up(mh + up(wh * b.d));
      if (b.d > 0)
        off = up(off + wh);
    }
    p->zlo = zl;
    p->zhi = zh;
    p->mlo = std::max(0., down(ml / zh));
    p->mhi = up(mh / zl);
    p->off = up(off / zl);
    double lo = 0, hi = 0;
    for (size_t j = 0; j < groups.size(); j++) {
      lo = down(lo + excess(groups[j], std::min(1., up(p->eh[j] / zl)), false));
      hi = up(hi + excess(groups[j], std::max(0., down(p->el[j] / zh)), true));
    }
    p->lo = std::max(0., lo);
    p->hi = std::min(1., hi);
    if (p->hi < ub) {
      ub = p->hi;
      beta = beta0;
    }
    return p;
  }
  double bound(Ptr a, Ptr b) const {
    double radius = up(std::sqrt(
        up(up(b->beta - a->beta) * std::max(0., up(a->mhi - b->mlo)))));
    double lb =
        std::max({0., down(a->lo - radius / 2), down(b->lo - radius / 2),
                  down(std::min(a->lo, b->lo) - radius / 4)});
    double pos = 0, neg = 0;
    for (size_t j = 0; j < groups.size(); j++) {
      double qhi = std::min(1., up(a->eh[j] / b->zlo));
      double qlo = std::max(0., down(b->el[j] / a->zhi));
      pos = down(pos + excess(groups[j], qhi, false));
      neg = down(neg + deficit(groups[j], qlo));
    }
    return std::max({pos, neg, lb});
  }
  double warp_upper(double a, double b, double c) {
    double zh = 0.;
    std::vector<double> lower;
    for (auto block : groups) {
      double x = std::min(block.d, c), y = std::max(0., block.d - c);
      double e_hi = up(up(a * x) + up(b * std::max(0., up(y))));
      double e_lo =
          std::max(0., down(down(a * x) + down(b * std::max(0., down(y)))));
      lower.push_back(eneg(e_hi, false));
      zh = up(zh + up((block.h - block.l) * eneg(e_lo, true)));
    }
    double u = 0;
    for (size_t j = 0; j < groups.size(); j++) {
      u = up(u + excess(groups[j], std::max(0., down(lower[j] / zh)), true));
    }
    return std::min(1., u);
  }
  void run(double coldlo, double coldhi, double seed, double *out) {
    ub = coldhi;
    beta = INF;
    auto a = point(0);
    double B = 1;
    auto b = point(B);
    if (groups.size() == 1) {
      out[0] = coldlo;
      out[1] = coldhi;
      out[2] = 0;
      out[3] = 0;
      out[4] = 2;
      return;
    }
    while (b->off > tol * .25) {
      B *= 2;
      b = point(B);
    }
    if (std::isfinite(seed) && seed > 0)
      point(seed);
    double cold = std::max(0., down(coldlo - b->off));
    std::priority_queue<Interval> queue;
    double discarded = 1.;
    auto push = [&](Ptr l, Ptr r) {
      double v = bound(l, r);
      if (v >= ub - tol * .75)
        discarded = std::min(v, discarded);
      else
        queue.push({l, r, v});
    };
    push(a, b);
    while (true) {
      double low =
          std::min({discarded, cold, queue.empty() ? 1. : queue.top().lb});
      if (up(ub - low) < tol) {
        out[0] = low;
        out[1] = ub;
        out[2] = beta;
        out[3] = B;
        out[4] = evaluations;
        return;
      }
      if (queue.empty())
        throw 1;
      auto v = queue.top();
      queue.pop();
      double t = v.a->beta + (v.b->beta - v.a->beta) * .5;
      if (t == v.a->beta || t == v.b->beta)
        throw 2;
      auto mid = point(t);
      push(v.a, mid);
      push(mid, v.b);
    }
  }
};
} // namespace
extern "C" int temperature_interval(int n, const U *pl, const U *ph,
                                    const double *d, const double *tl,
                                    const double *th, double coldlo,
                                    double coldhi, double tol, double seed,
                                    double *out) {
  try {
    Solver(n, pl, ph, d, tl, th, tol).run(coldlo, coldhi, seed, out);
    return 0;
  } catch (...) {
    return 1;
  }
}

extern "C" double shape_upper(int n, const U *pl, const U *ph, const double *d,
                              const double *tl, const double *th, double a,
                              double b, double c) {
  return Solver(n, pl, ph, d, tl, th, 0.).warp_upper(a, b, c);
}
