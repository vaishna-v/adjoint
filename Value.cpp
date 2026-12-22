#include"Value.h"
#include<iostream>
#include<cmath>
#include<cassert>

std::ostream& operator<<(std::ostream& os, const Value& obj){
    os << "Value(data = " << obj.node->value << " grad = " << obj.node->grad << ")" << std::endl; 
    return os;
}

Node::Node(float value)
{
    this->value = value;
}


Value::Value(float value)
{
    this->node = std::make_shared<Node>(value);
}

float Value::data() const{
    return node->value;
}

float Value::grad() const{
    return node->grad;
}


Value operator+(const Value& a, const Value& b)
{
    Value result = Value(a.data() + b.data());
    result.node->children = {a.node, b.node};

    std::weak_ptr<Node> weakResult = result.node;
    auto left = a.node;
    auto right = b.node;

    result.node->backward_fn = [weakResult, left, right]()
    {
        auto output = weakResult.lock();

        if(!output) return;

        left->grad += output->grad*1;
        right->grad += output->grad*1;
    };

    return result;
}

Value operator*(const Value& a, const Value& b)
{
    Value result = Value(a.data() * b.data());
    result.node->children = {a.node, b.node};

    std::weak_ptr<Node> weakOutput = result.node;
    auto left = a.node;
    auto right = b.node;

    result.node->backward_fn = [weakOutput, left, right]()
    {
        auto output = weakOutput.lock();
        if(!output) return;
        left->grad += output->grad * right->value;
        right->grad += output->grad * left->value;
    };


    return result;
}

Value operator-(const Value& a, const Value& b)
{
    Value result = Value(a.data() - b.data());
    result.node->children = {a.node, b.node};

    std::weak_ptr<Node> weakOutput = result.node;
    auto left = a.node;
    auto right = b.node;

    result.node->backward_fn = [weakOutput, left, right](){
        auto output = weakOutput.lock();

        if(!output) return;

        left->grad += output->grad * 1.0;
        right->grad += output->grad * -1.0f;
    };

    return result;
}


Value operator/(const Value& a, const Value& b){
    assert(b.data() != 0.0f);

    Value result = Value(a.data()/b.data());
    result.node->children = {a.node, b.node};

    std::weak_ptr<Node> weakOutput = result.node;
    auto num = a.node;
    auto denom = b.node;

    result.node->backward_fn = [weakOutput, num, denom](){
        auto output = weakOutput.lock();

        if(!output) return;

        num->grad += (1/denom->value)*output->grad;
        denom->grad += -num->value * std::pow(denom->value, -2) * output->grad;
    };

    return result;

}













void Value::buildTopo(std::shared_ptr<Node> current, std::vector<std::shared_ptr<Node>>& nodes, std::unordered_set<Node*>& visited){
    
    if(visited.count(current.get())) return;


    visited.insert(current.get());


    for(auto& child: current->children)
        buildTopo(child, nodes, visited);
    

    nodes.push_back(current);


}
void Value::backward(){
    std::vector<std::shared_ptr<Node>> nodes;
    std::unordered_set<Node*> visited;

    buildTopo(this->node, nodes, visited);

    this->node->grad = 1.0f;
    for(auto it = nodes.rbegin(); it!=nodes.rend(); it++)
    {
        if((*it)->backward_fn)
            (*it)->backward_fn();
    }

}





