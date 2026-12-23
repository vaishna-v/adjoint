#pragma once
#include<vector>

class Tensor{
    private:
        std::vector<float> data;
        std::vector<int> shape;
    
    public:
        // Constructor for initialization-
        Tensor(const std::vector<float>& data, std::vector<int> shape = {});

        // Element access-
        float operator()(int i) const;              // 1d array (Vector)
        float operator()(int i, int j) const;       // 2d array (Matrix)
        float operator()(int i, int j, int k) const;  // Tensor

        int size() const;
        int dim() const;
        std::vector<int> getShape() const;
        void reshape(const std::vector<int>& newShape);
        Tensor transpose();
        float getSum();
        float getMean();

        friend Tensor matmul(const Tensor&a, const Tensor&b);
        friend Tensor operator+(const Tensor& lhs, const Tensor& rhs);
        friend Tensor operator-(const Tensor& lhs, const Tensor& rhs);
        friend Tensor operator*(const Tensor& lhs, const Tensor& rhs);
        friend Tensor operator/(const Tensor& lhs, const Tensor& rhs);

};


Tensor matmul(const Tensor&a, const Tensor& b);
