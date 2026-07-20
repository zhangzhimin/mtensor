#pragma once

#include <matazure/common.hpp>

namespace matazure{

namespace internal {

/// defines a stateless functor wrapping a binary operator, so the element-wise
/// tensor operators below can be generated from a single set of shared templates.
#define MATAZURE_DEFINE_BINARY_OP_FUNCTOR(name, op) \
struct name##_op { \
	template <typename _Lhs, typename _Rhs> \
	MATAZURE_GENERAL auto operator()(const _Lhs &lhs, const _Rhs &rhs) const->decltype(lhs op rhs) { \
		return lhs op rhs; \
	} \
};

//Arithmetic
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(add, +)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(sub, -)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(mul, *)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(div, /)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(mod, %)
//Bit
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(left_shift, <<)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(right_shift, >>)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(bit_or, |)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(bit_and, &)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(bit_xor, ^)
//Logic
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(or, ||)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(and, &&)
//Compare
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(gt, >)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(lt, <)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(ge, >=)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(le, <=)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(equal, ==)
MATAZURE_DEFINE_BINARY_OP_FUNCTOR(not_equal, !=)

#undef MATAZURE_DEFINE_BINARY_OP_FUNCTOR

/// element-wise (tensor, tensor) operator, linear indexing access
template <typename _T1, typename _T2, typename _Op>
struct linear_access_tensor_binary_operator {
private:
	_T1 x1_;
	_T2 x2_;
	_Op op_;

public:
	MATAZURE_STATIC_ASSERT_DIM_MATCHED(_T1, _T2);
	MATAZURE_STATIC_ASSERT_VALUE_TYPE_MATCHED(_T1, _T2);

	MATAZURE_GENERAL linear_access_tensor_binary_operator(_T1 x1, _T2 x2) : x1_(x1), x2_(x2) {}

	MATAZURE_GENERAL auto operator ()(int_t i) const->decltype(this->op_(this->x1_[i], this->x2_[i])){
		return op_(x1_[i], x2_[i]);
	}
};

/// element-wise (tensor, tensor) operator, array indexing access
template <typename _T1, typename _T2, typename _Op>
struct array_access_tensor_binary_operator {
private:
	_T1 x1_;
	_T2 x2_;
	_Op op_;

public:
	MATAZURE_STATIC_ASSERT_DIM_MATCHED(_T1, _T2);
	MATAZURE_STATIC_ASSERT_VALUE_TYPE_MATCHED(_T1, _T2);

	MATAZURE_GENERAL array_access_tensor_binary_operator(_T1 x1, _T2 x2) : x1_(x1), x2_(x2) {}

	MATAZURE_GENERAL auto operator ()(const pointi<_T1::rank> &idx) const->decltype(this->op_(this->x1_[idx], this->x2_[idx])){
		return op_(x1_[idx], x2_[idx]);
	}
};

/// element-wise (tensor, value) operator, linear indexing access
template <typename _T, typename _Op>
struct linear_access_tensor_value_binary_operator {
private:
	typedef typename _T::value_type value_type;

	_T x_;
	value_type v_;
	_Op op_;

public:
	MATAZURE_GENERAL linear_access_tensor_value_binary_operator(_T x, value_type v) : x_(x), v_(v) {}

	MATAZURE_GENERAL auto operator ()(int_t i) const->decltype(this->op_(this->x_[i], this->v_)){
		return op_(x_[i], v_);
	}
};

/// element-wise (tensor, value) operator, array indexing access
template <typename _T, typename _Op>
struct array_access_tensor_value_binary_operator {
private:
	typedef typename _T::value_type value_type;

	_T x_;
	value_type v_;
	_Op op_;

public:
	MATAZURE_GENERAL array_access_tensor_value_binary_operator(_T x, value_type v) : x_(x), v_(v) {}

	MATAZURE_GENERAL auto operator ()(const pointi<_T::rank> &idx) const->decltype(this->op_(this->x_[idx], this->v_)){
		return op_(x_[idx], v_);
	}
};

/// element-wise (value, tensor) operator, linear indexing access
template <typename _T, typename _Op>
struct linear_access_value_tensor_binary_operator {
private:
	typedef typename _T::value_type value_type;

	value_type v_;
	_T x_;
	_Op op_;

public:
	MATAZURE_GENERAL linear_access_value_tensor_binary_operator(value_type v, _T x) : v_(v), x_(x) {}

	MATAZURE_GENERAL auto operator ()(int_t i) const->decltype(this->op_(this->v_, this->x_[i])){
		return op_(v_, x_[i]);
	}
};

/// element-wise (value, tensor) operator, array indexing access
template <typename _T, typename _Op>
struct array_access_value_tensor_binary_operator {
private:
	typedef typename _T::value_type value_type;

	value_type v_;
	_T x_;
	_Op op_;

public:
	MATAZURE_GENERAL array_access_value_tensor_binary_operator(value_type v, _T x) : v_(v), x_(x) {}

	MATAZURE_GENERAL auto operator ()(const pointi<_T::rank> &idx) const->decltype(this->op_(this->v_, this->x_[idx])){
		return op_(v_, x_[idx]);
	}
};

}

//host tensor operations
#define TENSOR_BINARY_OPERATOR(name, op) \
template <typename _TS1, typename _TS2> \
inline enable_if_t< none_device_memory<_TS1, _TS2>::value && are_linear_access<_TS1, _TS2>::value, lambda_tensor<_TS1::rank, internal::linear_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>>> operator op(const tensor_expression<_TS1> &e_lhs, const tensor_expression<_TS2> &e_rhs) { \
	return make_lambda(e_lhs().shape(), internal::linear_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>(e_lhs(), e_rhs()), host_tag{}); \
} \
template <typename _TS1, typename _TS2> \
inline enable_if_t< none_device_memory<_TS1, _TS2>::value && !are_linear_access<_TS1, _TS2>::value, lambda_tensor<_TS1::rank, internal::array_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>>> operator op(const tensor_expression<_TS1> &e_lhs, const tensor_expression<_TS2> &e_rhs) { \
	return make_lambda(e_lhs().shape(), internal::array_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>(e_lhs(), e_rhs())); \
}

#define TENSOR_WITH_VALUE_BINARY_OPERATOR(name, op) \
template <typename _TS> \
inline enable_if_t< none_device_memory<_TS>::value && are_linear_access<_TS>::value, lambda_tensor<_TS::rank, internal::linear_access_tensor_value_binary_operator<_TS, internal::name##_op>>> operator op(const tensor_expression<_TS> &e_ts, typename _TS::value_type v) { \
	return make_lambda(e_ts().shape(), internal::linear_access_tensor_value_binary_operator<_TS, internal::name##_op>(e_ts(), v)); \
} \
\
template <typename _TS> \
inline enable_if_t< none_device_memory<_TS>::value && are_linear_access<_TS>::value, lambda_tensor<_TS::rank, internal::linear_access_value_tensor_binary_operator<_TS, internal::name##_op>>> operator op(typename _TS::value_type v, const tensor_expression<_TS> &e_ts) { \
	return make_lambda(e_ts().shape(), internal::linear_access_value_tensor_binary_operator<_TS, internal::name##_op>(v, e_ts())); \
} \
\
template <typename _TS> \
inline enable_if_t< none_device_memory<_TS>::value && !are_linear_access<_TS>::value, lambda_tensor<_TS::rank, internal::array_access_tensor_value_binary_operator<_TS, internal::name##_op>>> operator op(const tensor_expression<_TS> &e_ts, typename _TS::value_type v) { \
	return make_lambda(e_ts().shape(), internal::array_access_tensor_value_binary_operator<_TS, internal::name##_op>(e_ts(), v)); \
}\
\
template <typename _TS> \
inline enable_if_t< none_device_memory<_TS>::value && !are_linear_access<_TS>::value, lambda_tensor<_TS::rank, internal::array_access_value_tensor_binary_operator<_TS, internal::name##_op>>> operator op(typename _TS::value_type v, const tensor_expression<_TS> &e_ts) { \
	return make_lambda(e_ts().shape(), internal::array_access_value_tensor_binary_operator<_TS, internal::name##_op>(v, e_ts())); \
}

//device tensor operations
#define CU_TENSOR_BINARY_OPERATOR(name, op) \
template <typename _TS1, typename _TS2> \
inline enable_if_t<are_device_memory<_TS1, _TS2>::value && are_linear_access<_TS1, _TS2>::value, cuda::general_lambda_tensor<_TS1::rank, internal::linear_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>>> operator op(const tensor_expression<_TS1> &e_lhs, const tensor_expression<_TS2> &e_rhs) { \
	return make_lambda(e_lhs().shape(), internal::linear_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>(e_lhs(), e_rhs()), device_tag{}); \
} \
template <typename _TS1, typename _TS2> \
inline enable_if_t< are_device_memory<_TS1, _TS2>::value && !are_linear_access<_TS1, _TS2>::value, cuda::general_lambda_tensor<_TS1::rank, internal::array_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>>> operator op(const tensor_expression<_TS1> &e_lhs, const tensor_expression<_TS2> &e_rhs) { \
	return make_lambda(e_lhs().shape(), internal::array_access_tensor_binary_operator<_TS1, _TS2, internal::name##_op>(e_lhs(), e_rhs()), device_tag{}); \
}

#define CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(name, op) \
\
template <typename _TS> \
inline enable_if_t< are_device_memory<_TS>::value && are_linear_access<_TS>::value, cuda::general_lambda_tensor<_TS::rank, internal::linear_access_tensor_value_binary_operator<_TS, internal::name##_op>>> operator op(const tensor_expression<_TS> &e_ts, typename _TS::value_type v) { \
	return make_lambda(e_ts().shape(), internal::linear_access_tensor_value_binary_operator<_TS, internal::name##_op>(e_ts(), v), device_tag{}); \
} \
\
template <typename _TS> \
inline enable_if_t< are_device_memory<_TS>::value && are_linear_access<_TS>::value, cuda::general_lambda_tensor<_TS::rank, internal::linear_access_value_tensor_binary_operator<_TS, internal::name##_op>>> operator op(typename _TS::value_type v, const tensor_expression<_TS> &e_ts) { \
	return make_lambda(e_ts().shape(), internal::linear_access_value_tensor_binary_operator<_TS, internal::name##_op>(v, e_ts()), device_tag{}); \
} \
\
template <typename _TS> \
inline enable_if_t< are_device_memory<_TS>::value && !are_linear_access<_TS>::value, cuda::general_lambda_tensor<_TS::rank, internal::array_access_tensor_value_binary_operator<_TS, internal::name##_op>>> operator op(const tensor_expression<_TS> &e_ts, typename _TS::value_type v) { \
	return make_lambda(e_ts().shape(), internal::array_access_tensor_value_binary_operator<_TS, internal::name##_op>(e_ts(), v), device_tag{}); \
}\
\
template <typename _TS> \
inline enable_if_t< are_device_memory<_TS>::value && !are_linear_access<_TS>::value, cuda::general_lambda_tensor<_TS::rank, internal::array_access_value_tensor_binary_operator<_TS, internal::name##_op>>> operator op(typename _TS::value_type v, const tensor_expression<_TS> &e_ts) { \
	return make_lambda(e_ts().shape(), internal::array_access_value_tensor_binary_operator<_TS, internal::name##_op>(v, e_ts()), device_tag{}); \
}

//Arithmetic
TENSOR_BINARY_OPERATOR(add, +)
TENSOR_BINARY_OPERATOR(sub, -)
TENSOR_BINARY_OPERATOR(mul, *)
TENSOR_BINARY_OPERATOR(div, / )
TENSOR_BINARY_OPERATOR(mod, %)
TENSOR_WITH_VALUE_BINARY_OPERATOR(add, +)
TENSOR_WITH_VALUE_BINARY_OPERATOR(sub, -)
TENSOR_WITH_VALUE_BINARY_OPERATOR(mul, *)
TENSOR_WITH_VALUE_BINARY_OPERATOR(div, /)
TENSOR_WITH_VALUE_BINARY_OPERATOR(mod, %)
//Bit
TENSOR_BINARY_OPERATOR(left_shift, <<)
TENSOR_BINARY_OPERATOR(right_shift, >>)
TENSOR_BINARY_OPERATOR(bit_or, |)
TENSOR_BINARY_OPERATOR(bit_and, &)
TENSOR_BINARY_OPERATOR(bit_xor, ^)
TENSOR_WITH_VALUE_BINARY_OPERATOR(left_shift, <<)
TENSOR_WITH_VALUE_BINARY_OPERATOR(right_shift, >>)
TENSOR_WITH_VALUE_BINARY_OPERATOR(bit_or, |)
TENSOR_WITH_VALUE_BINARY_OPERATOR(bit_and, &)
TENSOR_WITH_VALUE_BINARY_OPERATOR(bit_xor, ^)
//Logic
TENSOR_BINARY_OPERATOR(or , ||)
TENSOR_BINARY_OPERATOR(and, &&)
TENSOR_WITH_VALUE_BINARY_OPERATOR(or , ||)
TENSOR_WITH_VALUE_BINARY_OPERATOR(and, &&)
//Compapre
TENSOR_BINARY_OPERATOR(gt, >)
TENSOR_BINARY_OPERATOR(lt, <)
TENSOR_BINARY_OPERATOR(ge, >=)
TENSOR_BINARY_OPERATOR(le, <=)
TENSOR_BINARY_OPERATOR(equal, ==)
TENSOR_BINARY_OPERATOR(not_equal, !=)
TENSOR_WITH_VALUE_BINARY_OPERATOR(gt, >)
TENSOR_WITH_VALUE_BINARY_OPERATOR(lt, <)
TENSOR_WITH_VALUE_BINARY_OPERATOR(ge, >=)
TENSOR_WITH_VALUE_BINARY_OPERATOR(le, <=)
TENSOR_WITH_VALUE_BINARY_OPERATOR(equal, ==)
TENSOR_WITH_VALUE_BINARY_OPERATOR(not_equal, !=)

#ifdef MATAZURE_CUDA
//Arithmetic
CU_TENSOR_BINARY_OPERATOR(add, +)
CU_TENSOR_BINARY_OPERATOR(sub, -)
CU_TENSOR_BINARY_OPERATOR(mul, *)
CU_TENSOR_BINARY_OPERATOR(div, /)
CU_TENSOR_BINARY_OPERATOR(mod, %)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(add, +)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(sub, -)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(mul, *)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(div, /)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(mod, %)
//Bit
CU_TENSOR_BINARY_OPERATOR(left_shift, <<)
CU_TENSOR_BINARY_OPERATOR(right_shift, >>)
CU_TENSOR_BINARY_OPERATOR(bit_or, |)
CU_TENSOR_BINARY_OPERATOR(bit_and, &)
CU_TENSOR_BINARY_OPERATOR(bit_xor, ^)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(left_shift, <<)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(right_shift, >>)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(bit_or, |)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(bit_and, &)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(bit_xor, ^)
//Logic
CU_TENSOR_BINARY_OPERATOR(or , ||)
CU_TENSOR_BINARY_OPERATOR(and, &&)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(or , ||)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(and, &&)
//Compapre
CU_TENSOR_BINARY_OPERATOR(gt, >)
CU_TENSOR_BINARY_OPERATOR(lt, <)
CU_TENSOR_BINARY_OPERATOR(ge, >=)
CU_TENSOR_BINARY_OPERATOR(le, <=)
CU_TENSOR_BINARY_OPERATOR(equal, ==)
CU_TENSOR_BINARY_OPERATOR(not_equal, !=)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(gt, >)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(lt, <)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(ge, >=)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(le, <=)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(equal, ==)
CU_TENSOR_WITH_VALUE_BINARY_OPERATOR(not_equal, !=)

#endif

}
