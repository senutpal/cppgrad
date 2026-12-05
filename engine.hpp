#pragma once
#include <cmath>
#include <vector>

enum class Op { Leaf, Add, Mul, Pow, Relu };

struct Node {
    double data = 0, grad = 0, aux = 0;
    int lhs = -1, rhs = -1;
    Op op = Op::Leaf;
};

inline std::vector<Node> tape;

struct Value {
    int id;

    Value(double x) {
        id = tape.size();
        tape.push_back({x});
    }
    Value(Node n) {
        id = tape.size();
        tape.push_back(n);
    }

    double &data() const { return tape[id].data; }
    double &grad() const { return tape[id].grad; }

    Value operator+(Value o) const {
        return Node{data() + o.data(), 0, 0, id, o.id, Op::Add};
    }
    Value operator*(Value o) const {
        return Node{data() * o.data(), 0, 0, id, o.id, Op::Mul};
    }
    Value pow(double e) const {
        return Node{std::pow(data(), e), 0, e, id, -1, Op::Pow};
    }
    Value relu() const {
        return Node{data() > 0 ? data() : 0, 0, 0, id, -1, Op::Relu};
    }
    Value operator-() const { return *this * Value(-1.0); }
    Value operator-(Value o) const { return *this + (-o); }
    Value operator/(Value o) const { return *this * o.pow(-1.0); }
};
