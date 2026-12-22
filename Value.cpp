#include"Value.h"
#include<iostream>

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
















#include <iostream>
#include "Value.h"

using namespace std;

Value calculate(Value& a, Value& b, Value& c)
{
    return (a + b) * c;
}

int main()
{
    // TEST 1: Basic addition
    cout << "\n--- TEST 1: Addition ---\n";
    {
        Value a(3), b(4);
        Value result = a + b;

        result.backward();

        cout << result << '\n';
        cout << a << b;
    }

    // TEST 2: Basic multiplication
    cout << "\n--- TEST 2: Multiplication ---\n";
    {
        Value a(3), b(4);
        Value result = a * b;

        result.backward();

        cout << result << '\n';
        cout << a << b;
    }

    // TEST 3: Chained operations
    cout << "\n--- TEST 3: Chained Operations ---\n";
    {
        Value a(3), b(4), c(5);

        Value x = a + b;
        Value result = x * c;

        result.backward();

        cout << result << '\n';
        cout << a << b << c;
    }

    // TEST 4: Shared node
    cout << "\n--- TEST 4: Shared Node ---\n";
    {
        Value a(2), b(3);

        Value x = a * b;
        Value result = x * x + x;

        result.backward();

        cout << result << '\n';
        cout << a << b;
    }

    // TEST 5: Expression chaining
    cout << "\n--- TEST 5: Expression Chaining ---\n";
    {
        Value a(2), b(3), c(4), d(5);

        Value result = a + b * c + d;

        result.backward();

        cout << result << '\n';
        cout << a << b << c << d;
    }

    // TEST 6: Intermediate nodes surviving function return
    cout << "\n--- TEST 6: Function Return ---\n";
    {
        Value a(2), b(3), c(4);

        Value result = calculate(a, b, c);

        result.backward();

        cout << result << '\n';
        cout << a << b << c;
    }

    // TEST 7: Node destruction
    cout << "\n--- TEST 7: Node Destruction ---\n";
    {
        Value a(2), b(3), c(4);

        Value result = a + b * c;

        result.backward();

        cout << "Leaving scope...\n";
    }
    cout << "Scope exited.\n";

    // TEST 8: Repeated backward calls
    cout << "\n--- TEST 8: Repeated Backward ---\n";
    {
        Value a(3), b(4);
        Value result = a * b;

        result.backward();

        cout << "First backward:\n";
        cout << a << b;

        result.backward();

        cout << "Second backward:\n";
        cout << a << b;
    }

    // TEST 9: Gradient accumulation from multiple paths
    cout << "\n--- TEST 9: Multiple Paths ---\n";
    {
        Value a(3);

        Value x = a * a;
        Value y = a + a;
        Value result = x + y;

        result.backward();

        cout << result << '\n';
        cout << a;
    }

    // TEST 10: Complex expression
    cout << "\n--- TEST 10: Complex Expression ---\n";
    {
        Value a(2), b(3), c(4), d(5);

        Value x = a * b;
        Value y = c + d;
        Value z = x * y;
        Value result = z + a * c;

        result.backward();

        cout << result << '\n';
        cout << a << b << c << d;
    }

    return 0;
}