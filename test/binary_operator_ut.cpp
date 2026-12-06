#include <matazure/tensor>
#include <gtest/gtest.h>

using namespace matazure;
using namespace testing;

TEST(BinaryOperatorTest, LinearTensorAndScalarOperations) {
	tensor<int, 2> lhs(3, 4);
	tensor<int, 2> rhs(3, 4);
	fill(lhs, 4);
	fill(rhs, 2);

	auto result = ((lhs + rhs) * 2 - lhs / rhs).persist();
	auto comparison = (lhs > rhs).persist();

	EXPECT_EQ(10, result[0]);
	EXPECT_TRUE(comparison[0]);
}

TEST(BinaryOperatorTest, ArrayTensorAndReverseScalarOperations) {
	auto lhs = make_lambda(pointi<2>{3, 4}, [](pointi<2> idx) {
		return idx[0] + idx[1];
	});
	auto rhs = make_lambda(pointi<2>{3, 4}, [](pointi<2> idx) {
		return idx[0] * idx[1];
	});

	auto sum = (lhs + rhs).persist();
	auto reverse_sub = (4 - lhs).persist();
	auto reverse_shift = (1 << lhs).persist();

	pointi<2> idx{1, 2};
	EXPECT_EQ(5, sum[idx]);
	EXPECT_EQ(1, reverse_sub[idx]);
	EXPECT_EQ(8, reverse_shift[idx]);
}


TEST(BinaryOperatorTest, LogicalOperatorsShortCircuit) {
	tensor<int, 1> zero(4);
	tensor<int, 1> one(4);
	fill(zero, 0);
	fill(one, 1);

	auto and_result = (zero && (1 / zero)).persist();
	auto or_result = (one || (1 / zero)).persist();

	EXPECT_FALSE(and_result[0]);
	EXPECT_TRUE(or_result[0]);
}

TEST(BinaryOperatorTest, PointValueOperations) {
	typedef point<byte, 3> rgb;

	tensor<rgb, 2> source(4, 4);
	fill(source, rgb::all(128));
	auto normalized = cast<pointf<3>>(stride(source - rgb::all(128), 2)) / pointf<3>::all(128.0f);
	auto result = normalized.persist();

	EXPECT_EQ(0.0f, result[0][0]);
}
