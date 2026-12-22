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







int main()
{
    // TEST 1: Basic subtraction
    std::cout << "\n--- TEST 1: Subtraction ---\n";
    {
        Value a(10), b(4);
        Value result = a - b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 2: Negative subtraction result
    std::cout << "\n--- TEST 2: Negative Result ---\n";
    {
        Value a(3), b(8);
        Value result = a - b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 3: Basic division
    std::cout << "\n--- TEST 3: Division ---\n";
    {
        Value a(10), b(2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 4: Fractional division
    std::cout << "\n--- TEST 4: Fractional Division ---\n";
    {
        Value a(7), b(2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 5: Negative denominator
    std::cout << "\n--- TEST 5: Negative Denominator ---\n";
    {
        Value a(10), b(-2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 6: Negative numerator
    std::cout << "\n--- TEST 6: Negative Numerator ---\n";
    {
        Value a(-10), b(2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 7: Both negative
    std::cout << "\n--- TEST 7: Both Negative ---\n";
    {
        Value a(-10), b(-2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 8: Chained operations
    std::cout << "\n--- TEST 8: Chained Operations ---\n";
    {
        Value a(20), b(5), c(3);

        Value result = (a - b) / c;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b << c;
    }

    // TEST 9: Shared node with division
    std::cout << "\n--- TEST 9: Shared Node ---\n";
    {
        Value a(6), b(3);

        Value x = a / b;
        Value result = x * x + x;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 10: Complex expression
    std::cout << "\n--- TEST 10: Complex Expression ---\n";
    {
        Value a(12), b(3), c(4), d(2);

        Value x = a / b;
        Value y = c - d;
        Value result = x * y + a / c;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b << c << d;
    }

    return 0;
}


