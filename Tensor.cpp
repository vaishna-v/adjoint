#include "Tensor.h"
#include<cassert>
#include<iostream>
#include<numeric>

Tensor::Tensor(const std::vector<float>& data, std::vector<int> shape){
    int elements = 1;
    for(int i: shape)   elements*=i;

    assert(shape.empty() || elements == data.size());

    this->data = data;
    this->shape = shape;
    if(shape.empty())
        this->shape = std::vector<int>(1, data.size());
}

int Tensor::size() const{
    return this->data.size();
}

int Tensor::dim() const{
    return this->shape.size();
}

std::vector<int> Tensor::getShape() const{
    return this->shape; 
}


float Tensor::operator()(int i) const{
    assert(this->dim() == 1);
    assert(i < this->size());

    return this->data[i];
}

float Tensor::operator()(int i, int j) const{
    assert(this->dim() == 2);
    assert(i>=0 && i < shape[0]);
    assert(j>=0 && j < shape[1]);

    int index = i * shape[1] + j;
    assert(index < this->size());
    return this->data[index];
}

float Tensor::operator()(int i, int j, int k) const{
    assert(this->dim() == 3);
    assert(i>=0 && i<shape[0]);
    assert(j>=0 && j<shape[1]);
    assert(k>=0 && k<shape[1]);


    int index = i*shape[1]*shape[2] + shape[2]*j + k;
    assert(index < this->size());
    return this->data[index];
}

void Tensor::reshape(const std::vector<int>& newShape){
    int elements = 1;
    for(int i: shape)   elements*=i;

    assert(elements == data.size());

    this->shape = newShape;
}

// must be only perfoemd on a 2d tensor
Tensor Tensor::transpose(){
    assert(this->dim() == 2);

    std::vector<float> newData = this->data;
    std::vector<int> newShape = this->shape;
    std::swap(newShape[0], newShape[1]);

    for(int i=0; i<newShape[0]; i++){
        for(int j=0; j<newShape[1]; j++){
            newData[i*newShape[1] + j] = this->data[j*this->shape[1] + i];
        }
    }

    return Tensor(newData, newShape);
}

float Tensor::getSum(){
    return std::accumulate(this->data.begin(), this->data.end(), 0);
}

float Tensor::getMean(){
    return this->getSum() / this->size();
}









// Operations on tensors

Tensor operator+(const Tensor& lhs, const Tensor& rhs){
    assert(lhs.getShape() == rhs.getShape());

    int n = lhs.data.size();
    std::vector<float> result(n);
    for(int i = 0; i < n; i++)
        result[i] = lhs.data[i] + rhs.data[i];

    return Tensor(result, lhs.getShape());
}

Tensor operator-(const Tensor& lhs, const Tensor& rhs){
    assert(lhs.getShape() == rhs.getShape());

    int n = lhs.data.size();
    std::vector<float> result(n);
    for(int i = 0; i < n; i++)
        result[i] = lhs.data[i] - rhs.data[i];

    return Tensor(result, lhs.getShape());

}

Tensor operator/(const Tensor& lhs, const Tensor& rhs){
    assert(lhs.getShape() == rhs.getShape());

    int n = lhs.data.size();
    std::vector<float> result(n);
    for(int i = 0; i < n; i++)
    {
        assert(rhs.data[i] != 0);
        result[i] = lhs.data[i] / rhs.data[i];
    }

    return Tensor(result, lhs.getShape());

}

Tensor operator*(const Tensor& lhs, const Tensor& rhs){
    assert(lhs.getShape() == rhs.getShape());

    int n = lhs.data.size();
    std::vector<float> result(n);
    for(int i = 0; i < n; i++)
        result[i] = lhs.data[i] * rhs.data[i];

    return Tensor(result, lhs.getShape());
}


// i am not sure regarding higher dimensional tensors, this function is only for matrices (2d tensors) as name suggests
Tensor matmul(const Tensor& lhs, const Tensor& rhs){
    assert(lhs.dim() == rhs.dim() && lhs.dim() == 2);
    assert(lhs.shape[1] == rhs.shape[0]);   // axb and bxc

    int a = lhs.shape[0];
    int b = lhs.shape[1];
    int c = rhs.shape[1];

    std::vector<float> result(a*c, 0);

    for(int i = 0; i < a; i++){
        for(int j = 0; j < c; j++){
            for(int k = 0; k < b; k++)
                result[i*c + j] += lhs(i, k)*rhs(k, j); 
        }
    }
    return Tensor(result, {a, c});
}



// overloading << to print vector value-
template<typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec){
    os << "[";
    for(int i = 0; i < vec.size(); i++){
        os << vec[i];
        if(i+1 < vec.size()){
            os << ", ";
        }
    }
    os << "]";
    return os;
}