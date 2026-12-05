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

    void backward() const {
        tape[id].grad = 1.0;
        for (int i = id; i >= 0; --i) {
            Node &n = tape[i];
            if (n.op == Op::Add) {
                tape[n.lhs].grad += n.grad;
                tape[n.rhs].grad += n.grad;
            } else if (n.op == Op::Mul) {
                tape[n.lhs].grad += tape[n.rhs].data * n.grad;
                tape[n.rhs].grad += tape[n.lhs].data * n.grad;
            } else if (n.op == Op::Pow) {
                tape[n.lhs].grad +=
                    n.aux * std::pow(tape[n.lhs].data, n.aux - 1) * n.grad;
            } else if (n.op == Op::Relu) {
                tape[n.lhs].grad += (n.data > 0) * n.grad;
            }
        }
    }
};
