// RUN: %cladclang %s -I%S/../../include -Xclang -print-stats -o%t >%t.log 2>&1
// RUN: %filecheck %s < %t.log
// RUN: FileCheck %s --check-prefix=ABSENT < %t.log
// RUN: %t | %filecheck_exec %s
// RUN: %cladclang %s -I%S/../../include -Xclang -print-stats -Xclang -plugin-arg-clad -Xclang -disable-tbr -o%t >%t.log 2>&1
// RUN: %filecheck %s < %t.log
// RUN: FileCheck %s --check-prefix=ABSENT < %t.log
// RUN: %t | %filecheck_exec %s

// Check the entire request graph and code dump independently of emission order.
// ABSENT-NOT: name={{(id1|inner|getBox|hidden|odd|toRef)}}, order=1, mode=pullback
// ABSENT-NOT: name={{(hidden|product|first|max|move|forward)}}, order=1, mode=reverse_forw
// ABSENT-NOT: {{(id1|inner|getBox|hidden|odd|toRef)}}_pullback
// ABSENT-NOT: {{(hidden|product|first|max|move|forward)}}_reverse_forw

// A custom pullback replaces the reverse sweep. The forward sweep still
// needs the adjoint of the reference returned through the nested calls.
#include "clad/Differentiator/Differentiator.h"
#include <algorithm>
#include <cstdio>
#include <utility>

// Issue #1628. The seed reaches x through z even with an empty pullback.
double& id1(double& ref) { return ref; }
double& id2(double& ref) { return id1(ref); }
namespace clad::custom_derivatives {
void id2_pullback(double& ref, double* d_ref) {}
} // namespace clad::custom_derivatives
double test(double x, double y) {
  double& z = id2(x);
  return z;
}

// CHECK: name=id1, order=1, mode=reverse_forw
// CHECK-NEXT: name=id2, order=1, mode=reverse_forw
// CHECK-NEXT: name=id2, order=1, mode=pullback
// CHECK: id1_reverse_forw(double &
// CHECK: id2_reverse_forw(double &
// CHECK: = id1_reverse_forw(
// CHECK: void test_grad(
// CHECK: = id2_reverse_forw(
// CHECK: double &_d_z = {{.*}}.adjoint;
// CHECK: _d_z += 1;

double& inner(double& x) { return x; }
double&& outer(double& x) {
  x *= 3;
  return std::move(inner(std::forward<double&>(x)));
}

struct Box {
  double value;
};
Box& getBox(Box& b) { return b; }
Box& wrapBox(Box& b) { return getBox(b); }

double& hidden(double& x) { return x; }
double& supplied(double& x) { return hidden(x); }
double product(double x, double y) { return x * y; }

const double& first(const double& x, const double& y) { return x; }

// The definition of each forward pass needs the other one.
double* odd(double& x, int n);
double* even(double& x, int n) {
  if (!n)
    return &x;
  return odd(x, n - 1);
}
double* odd(double& x, int n) { return even(x, n - 1); }

namespace clad::custom_derivatives {
void outer_pullback(double&, double* dx) { *dx *= 3; }
void even_pullback(double&, int, double*, int*) {}
void first_pullback(const double&, const double&, double seed, double* dx,
                    double*) {
  *dx += seed;
}
void wrapBox_pullback(Box&, Box*) {}
void supplied_pullback(double&, double*) {}
clad::ValueAndAdjoint<double&, double&> supplied_reverse_forw(double& x,
                                                             double& dx) {
  return {x, dx};
}
void product_pullback(double x, double y, double seed, double* dx, double* dy) {
  *dx += y * seed;
  *dy += x * seed;
}
} // namespace clad::custom_derivatives

double repeated(double x, double y) {
  double&& a = outer(x);
  double&& b = outer(y);
  return a + 2 * b;
}

// CHECK: inner_reverse_forw(double &
// CHECK: outer_reverse_forw(double &
// CHECK: = inner_reverse_forw(
// CHECK: void repeated_grad(
// CHECK-COUNT-2: = outer_reverse_forw(
// CHECK-COUNT-2: clad::custom_derivatives::outer_pullback(

double readBox(Box& b) {
  const Box& r = wrapBox(b);
  return r.value;
}

// CHECK: getBox_reverse_forw(
// CHECK: wrapBox_reverse_forw(
// CHECK: = getBox_reverse_forw(
// CHECK: void readBox_grad(
// CHECK: = wrapBox_reverse_forw(

// Neither a supplied forward pass nor a scalar result needs a new helper.
double control(double x, double y) {
  double& z = supplied(y);
  return product(x, z);
}

// CHECK: void control_grad(
// CHECK: clad::custom_derivatives::supplied_reverse_forw(
// CHECK: clad::custom_derivatives::product_pullback(

// A const-reference pullback already receives the result seed.
double seeded(double x, double y) { return first(x, y); }

// CHECK: void seeded_grad(
// CHECK: clad::custom_derivatives::first_pullback(

double recurse(double x) { return *even(x, 2); }

// CHECK: even_reverse_forw({{.*}});
// CHECK: odd_reverse_forw({{.*}}) {
// CHECK: = even_reverse_forw(
// CHECK: even_reverse_forw({{.*}}) {
// CHECK: = odd_reverse_forw(

// A copied const reference needs no alias. Taking its address does.
// A second gradient calls that same helper with a seeded custom pullback.
const double& pick(const double& x) { return x; }
const double* address(double& x) {
  double y = std::max(x, 0.);
  if (y > 0)
    return &pick(x);
  return &x;
}

struct Ref {
  double& r;
};
Ref toRef(double& x) { return {x}; }
double& throughRef(double& x) { return toRef(x).r; }

namespace clad::custom_derivatives {
void pick_pullback(const double&, double seed, double* dx) { *dx += seed; }
void address_pullback(double&, double*) {}
void throughRef_pullback(double&, double*) {}
} // namespace clad::custom_derivatives

double viaPointer(double x) { return *address(x); }
double viaSeed(double x) { return pick(x); }
double viaRecord(double x) { return throughRef(x); }

// CHECK: pick_reverse_forw(const double &
// CHECK: address_reverse_forw(double &
// CHECK: = pick_reverse_forw(
// CHECK: void viaPointer_grad(
// CHECK: void viaSeed_grad(
// CHECK-NOT: pick_reverse_forw
// CHECK: clad::custom_derivatives::pick_pullback(
// CHECK-NOT: pick_reverse_forw
// CHECK: toRef_reverse_forw(double &
// CHECK: throughRef_reverse_forw(double &
// CHECK: = toRef_reverse_forw(
// CHECK: void viaRecord_grad(

int main() {
  double dx = 0, dy = 0;
  clad::gradient(test).execute(3, 5, &dx, &dy);
  std::printf("identity %g %g\n", dx, dy); // CHECK-EXEC: identity 1 0

  dx = dy = 0;
  clad::gradient(repeated).execute(3, 5, &dx, &dy);
  std::printf("refs %g %g\n", dx, dy); // CHECK-EXEC: refs 3 6

  Box b{3}, db{};
  clad::gradient(readBox).execute(b, &db);
  std::printf("box %g\n", db.value); // CHECK-EXEC: box 1

  dx = dy = 0;
  clad::gradient(control).execute(3, 5, &dx, &dy);
  std::printf("control %g %g\n", dx, dy); // CHECK-EXEC: control 5 3

  dx = dy = 0;
  clad::gradient(seeded).execute(3, 5, &dx, &dy);
  std::printf("seed %g %g\n", dx, dy); // CHECK-EXEC: seed 1 0

  dx = 0;
  clad::gradient(recurse).execute(3, &dx);
  std::printf("cycle %g\n", dx); // CHECK-EXEC: cycle 1

  dx = dy = 0;
  clad::gradient(viaPointer).execute(3, &dx);
  clad::gradient(viaSeed).execute(3, &dy);
  std::printf("pointer and seed %g %g\n", dx, dy); // CHECK-EXEC: pointer and seed 1 1

  dx = 0;
  clad::gradient(viaRecord).execute(3, &dx);
  std::printf("record %g\n", dx); // CHECK-EXEC: record 1
}
