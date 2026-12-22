#pragma once

#include<functional>
#include<ostream>
#include<memory>
#include<unordered_set>
#include<iostream>  

struct Node{
    float value;
    float grad = 0.0f;

    std::vector<std::shared_ptr<Node>> children;
    std::function<void()> backward_fn;

    Node(float value);

    ~Node()
{
    std::cout << "Node destroyed: " << value << '\n';
}
};


class Value
{
    public:
        std::shared_ptr<Node> node;
        
        static void buildTopo(std::shared_ptr<Node> current, std::vector<std::shared_ptr<Node>>& nodes, std::unordered_set<Node*>& visited);
        void backward();

        // functions-
        Value(float value);
        float data() const;
        float grad() const;
        
        // for printing-
        friend std::ostream& operator<<(std::ostream& os, const Value& obj);

        // operator-
        friend Value operator+(const Value& a, const Value& b);
        friend Value operator*(const Value& a, const Value& b);
        friend Value operator-(const Value& a, const Value& b);
        friend Value operator/(const Value& a, const Value& b);
};