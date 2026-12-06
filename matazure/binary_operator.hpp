#pragma once

#include <matazure/common.hpp>

namespace matazure {
namespace internal {

template <typename _Value>
struct scalar_operand {
	typedef decay_t<_Value> value_type;

	MATAZURE_GENERAL explicit scalar_operand(_Value value) : value_(value) {}

	template <typename _Index>
	MATAZURE_GENERAL const value_type &operator[](_Index) const {
		return value_;
	}

private:
	value_type value_;
};

struct logical_and_binary_op;
struct logical_or_binary_op;

template <typename _Op>
struct binary_invoker {
	template <typename _Lhs, typename _Rhs, typename _Index>
	MATAZURE_GENERAL static auto apply(const _Lhs &lhs, const _Rhs &rhs, const _Index &index)
		-> decltype(_Op{}(lhs[index], rhs[index])) {
		return _Op{}(lhs[index], rhs[index]);
	}
};

template <>
struct binary_invoker<logical_and_binary_op> {
	template <typename _Lhs, typename _Rhs, typename _Index>
	MATAZURE_GENERAL static auto apply(const _Lhs &lhs, const _Rhs &rhs, const _Index &index)
		-> decltype(lhs[index] && rhs[index]) {
		return lhs[index] && rhs[index];
	}
};

template <>
struct binary_invoker<logical_or_binary_op> {
	template <typename _Lhs, typename _Rhs, typename _Index>
	MATAZURE_GENERAL static auto apply(const _Lhs &lhs, const _Rhs &rhs, const _Index &index)
		-> decltype(lhs[index] || rhs[index]) {
		return lhs[index] || rhs[index];
	}
};

template <typename _Access, int_t _Rank, typename _Lhs, typename _Rhs, typename _Op>
struct binary_elementwise_op;

template <int_t _Rank, typename _Lhs, typename _Rhs, typename _Op>
struct binary_elementwise_op<linear_index, _Rank, _Lhs, _Rhs, _Op> {
private:
	_Lhs lhs_;
	_Rhs rhs_;

public:
	MATAZURE_GENERAL binary_elementwise_op(_Lhs lhs, _Rhs rhs) :
		lhs_(lhs), rhs_(rhs)
	{ }

	MATAZURE_GENERAL auto operator()(int_t i) const -> decltype(binary_invoker<_Op>::apply(this->lhs_, this->rhs_, i)) {
		return binary_invoker<_Op>::apply(lhs_, rhs_, i);
	}
};

template <int_t _Rank, typename _Lhs, typename _Rhs, typename _Op>
struct binary_elementwise_op<array_index, _Rank, _Lhs, _Rhs, _Op> {
private:
	_Lhs lhs_;
	_Rhs rhs_;

public:
	MATAZURE_GENERAL binary_elementwise_op(_Lhs lhs, _Rhs rhs) :
		lhs_(lhs), rhs_(rhs)
	{ }

	MATAZURE_GENERAL auto operator()(pointi<_Rank> idx) const -> decltype(binary_invoker<_Op>::apply(this->lhs_, this->rhs_, idx)) {
		return binary_invoker<_Op>::apply(lhs_, rhs_, idx);
	}
};

template <typename ..._Tensors>
using expression_access = conditional_t<are_linear_access<_Tensors...>::value, linear_index, array_index>;

template <typename ..._Tensors>
using expression_memory_tag = conditional_t<are_device_memory<_Tensors...>::value, device_tag, host_tag>;

template <typename _Op, typename _TS1, typename _TS2>
inline auto make_binary_expression(const tensor_expression<_TS1> &e_lhs, const tensor_expression<_TS2> &e_rhs) {
	MATAZURE_STATIC_ASSERT_DIM_MATCHED(_TS1, _TS2);
	MATAZURE_STATIC_ASSERT_VALUE_TYPE_MATCHED(_TS1, _TS2);
	static_assert(none_device_memory<_TS1, _TS2>::value || are_device_memory<_TS1, _TS2>::value,
		"can not operate tensors on different memory types");

	typedef expression_access<_TS1, _TS2> access_type;
	typedef binary_elementwise_op<access_type, _TS1::rank, _TS1, _TS2, _Op> functor_type;
	return make_lambda(e_lhs().shape(), functor_type(e_lhs(), e_rhs()), expression_memory_tag<_TS1, _TS2>{});
}

template <typename _Op, typename _TS>
inline auto make_tensor_value_expression(const tensor_expression<_TS> &e_ts, typename _TS::value_type value) {
	typedef scalar_operand<typename _TS::value_type> scalar_type;
	typedef expression_access<_TS> access_type;
	typedef binary_elementwise_op<access_type, _TS::rank, _TS, scalar_type, _Op> functor_type;
	return make_lambda(e_ts().shape(), functor_type(e_ts(), scalar_type(value)), expression_memory_tag<_TS>{});
}

template <typename _Op, typename _TS>
inline auto make_value_tensor_expression(typename _TS::value_type value, const tensor_expression<_TS> &e_ts) {
	typedef scalar_operand<typename _TS::value_type> scalar_type;
	typedef expression_access<_TS> access_type;
	typedef binary_elementwise_op<access_type, _TS::rank, scalar_type, _TS, _Op> functor_type;
	return make_lambda(e_ts().shape(), functor_type(scalar_type(value), e_ts()), expression_memory_tag<_TS>{});
}

}

#define MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(name, op) \
namespace internal { \
struct name##_binary_op { \
	template <typename _Lhs, typename _Rhs> \
	MATAZURE_GENERAL auto operator()(const _Lhs &lhs, const _Rhs &rhs) const -> decltype(lhs op rhs) { \
		return lhs op rhs; \
	} \
}; \
} \
template <typename _TS1, typename _TS2> \
inline auto operator op(const tensor_expression<_TS1> &e_lhs, const tensor_expression<_TS2> &e_rhs) \
	-> decltype(internal::make_binary_expression<internal::name##_binary_op>(e_lhs, e_rhs)) { \
	return internal::make_binary_expression<internal::name##_binary_op>(e_lhs, e_rhs); \
} \
template <typename _TS> \
inline auto operator op(const tensor_expression<_TS> &e_ts, typename _TS::value_type value) \
	-> decltype(internal::make_tensor_value_expression<internal::name##_binary_op>(e_ts, value)) { \
	return internal::make_tensor_value_expression<internal::name##_binary_op>(e_ts, value); \
} \
template <typename _TS> \
inline auto operator op(typename _TS::value_type value, const tensor_expression<_TS> &e_ts) \
	-> decltype(internal::make_value_tensor_expression<internal::name##_binary_op>(value, e_ts)) { \
	return internal::make_value_tensor_expression<internal::name##_binary_op>(value, e_ts); \
}

// Arithmetic
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(add, +)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(sub, -)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(mul, *)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(div, /)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(mod, %)

// Bit
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(left_shift, <<)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(right_shift, >>)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(bit_or, |)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(bit_and, &)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(bit_xor, ^)

// Logic
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(logical_or, ||)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(logical_and, &&)

// Compare
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(gt, >)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(lt, <)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(ge, >=)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(le, <=)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(equal, ==)
MATAZURE_DEFINE_ELEMENTWISE_OPERATOR(not_equal, !=)

#undef MATAZURE_DEFINE_ELEMENTWISE_OPERATOR

}
