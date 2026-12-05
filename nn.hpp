#pragma once
#include "engine.hpp"
#include <random>

inline double rand_uniform() {
    static std::mt19937 gen(42);
    static std::uniform_real_distribution<double> dist(-1.0, 1.0);
    return dist(gen);
}

struct Neuron {
    std::vector<Value> w;
    Value b{0.0};
    bool nonlin;

    Neuron(int nin, bool nonlin = true) {
        this->nonlin = nonlin;
        for (int i = 0; i < nin; ++i)
            w.push_back(Value(rand_uniform()));
    }

    Value operator()(const std::vector<Value> &x) const {
        Value act = b;
        for (size_t i = 0; i < w.size(); ++i)
            act = act + w[i] * x[i];
        return nonlin ? act.relu() : act;
    }

    std::vector<Value> parameters() const {
        auto p = w;
        p.push_back(b);
        return p;
    }
};

struct Layer {
    std::vector<Neuron> neurons;

    Layer(int nin, int nout, bool nonlin = true) {
        for (int i = 0; i < nout; ++i)
            neurons.push_back(Neuron(nin, nonlin));
    }

    std::vector<Value> operator()(const std::vector<Value> &x) const {
        std::vector<Value> out;
        for (const auto &n : neurons)
            out.push_back(n(x));
        return out;
    }

    std::vector<Value> parameters() const {
        std::vector<Value> p;
        for (const auto &n : neurons) {
            auto np = n.parameters();
            p.insert(p.end(), np.begin(), np.end());
        }
        return p;
    }
};

struct MLP {
    std::vector<Layer> layers;

    MLP(int nin, const std::vector<int> &nouts) {
        int in = nin;
        for (size_t i = 0; i < nouts.size(); ++i) {
            bool nonlin = (i != nouts.size() - 1);
            layers.push_back(Layer(in, nouts[i], nonlin));
            in = nouts[i];
        }
    }

    std::vector<Value> operator()(std::vector<Value> x) const {
        for (const auto &layer : layers)
            x = layer(x);
        return x;
    }

    std::vector<Value> parameters() const {
        std::vector<Value> p;
        for (const auto &layer : layers) {
            auto lp = layer.parameters();
            p.insert(p.end(), lp.begin(), lp.end());
        }
        return p;
    }

    void zero_grad() const {
        for (const auto &p : parameters())
            p.grad() = 0.0;
    }
};
