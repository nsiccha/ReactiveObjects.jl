@testitem "Grouped outputs stay coherent" begin
    using ReactiveObjects, Test

    const calls = Dict(:pair => 0, :consumer => 0, :first => 0, :later => 0)
    pair(x) = (calls[:pair] += 1; (x, 2x))
    consumer(a) = (calls[:consumer] += 1; 3a)
    first_value(x) = (calls[:first] += 1; x)
    later_pair(x) = (calls[:later] += 1; (10x, 20x))
    reset_calls!() = foreach(key -> calls[key] = 0, keys(calls))

    @reactive _pair(x) = begin
        a, b = pair(x)
        c = consumer(a)
        d = a + b
    end

    @reactive _overlap(x) = begin
        a = first_value(x)
        c = consumer(a)
        a, b = later_pair(x)
        d = b + c
    end

    @reactive _self_overlap(x) = begin
        a = first_value(x)
        c = consumer(a)
        a, b = later_pair(a)
        d = b + c
    end

    @reactive _nested(x) = begin
        (a, b), c = ((x, 2x), 3x)
        d = a + b + c
    end

    group_values(x) = x == 1.0 ? ([5.0, 6.0], Any[7.0, "bad"]) : ([x, 2x], [3x, 4x])
    @reactive _group_failure(x) = begin
        a, b = group_values(x)
        c = sum(a)
        d = sum(b)
    end

    @reactive _scalar_force(x) = begin
        a = x + 1
        b = 2a
    end

    @reactive _empty() = begin end
    @reactive _input_only(x) = begin end

    @testset "Empty and input-only kernels keep their restoration results" begin
        @test restore!(_empty()) === (;)
        @test restore!(_input_only(3.0)) === 3.0
    end

    @testset "A sibling read invalidates cached consumers of an override" begin
        obj = _pair(1.0)
        reset_calls!()
        obj.x = 2.0
        obj.a = 99.0
        @test obj.c == 297.0
        @test calls[:pair] == 0
        @test calls[:consumer] == 1
        @test obj.b == 4.0
        @test obj.a == 2.0
        @test !ReactiveObjects.isvalid(obj, :c)
        @test obj.c == 6.0
        @test obj.d == 6.0
        @test calls[:pair] == 1
        @test calls[:consumer] == 2
        @test obj.c == 6.0
        @test calls[:consumer] == 2
    end

    @testset "Consumer inputs are refreshed after a grouped write" begin
        obj = _pair(1.0)
        obj.x = 2.0
        obj.a = 99.0
        reset_calls!()
        @test obj.d == 6.0
        @test obj.d == obj.a + obj.b
        @test calls[:pair] == 1
        @test calls[:consumer] == 0

        obj.x = 3.0
        obj.a = 99.0
        obj.b = 100.0
        reset_calls!()
        @test obj.d == 199.0
        @test obj.c == 297.0
        @test calls[:pair] == 0
    end

    @testset "Explicit computation and non-forced restoration" begin
        obj = _pair(1.0)
        obj.a = 99.0
        @test obj.c == 297.0
        reset_calls!()
        ReactiveObjects.compute!(obj, :b)
        @test !ReactiveObjects.isvalid(obj, :c)
        @test obj.c == 3.0
        @test calls[:pair] == 1

        obj.x = 2.0
        obj.a = 99.0
        @test obj.c == 297.0
        reset_calls!()
        @test restore!(obj; force=false) == 6.0
        @test (obj.a, obj.b, obj.c, obj.d) == (2.0, 4.0, 6.0, 6.0)
        @test all(ReactiveObjects.valid(obj))
        @test calls[:pair] == 1
        @test calls[:consumer] == 1
        restore!(obj; force=false)
        @test calls[:pair] == 1
        @test calls[:consumer] == 1
        restore!(obj)
        @test calls[:pair] == 2
        @test calls[:consumer] == 2
    end

    @testset "An overlapping writer runs before its consumers" begin
        obj = _overlap(1.0)
        @test !ReactiveObjects.isvalid(obj, :c)
        @test !ReactiveObjects.isvalid(obj, :d)
        @test obj.d == 50.0
        @test (obj.a, obj.b, obj.c) == (10.0, 20.0, 30.0)
        obj.x = 2.0
        reset_calls!()
        @test obj.d == 100.0
        @test (obj.a, obj.b, obj.c) == (20.0, 40.0, 60.0)
        @test calls[:first] == 0
        @test calls[:later] == 1
        @test calls[:consumer] == 1
        obj.x = 3.0
        restore!(obj; force=false)
        @test (obj.a, obj.b, obj.c, obj.d) == (30.0, 60.0, 90.0, 150.0)
        @test all(ReactiveObjects.valid(obj))
    end

    @testset "An overlapping writer can need the earlier value" begin
        obj = _self_overlap(1.0)
        @test obj.d == 50.0
        obj.x = 2.0
        reset_calls!()
        @test obj.d == 100.0
        @test (obj.a, obj.b, obj.c) == (20.0, 40.0, 60.0)
        @test calls[:first] == 1
        @test calls[:later] == 1
        @test calls[:consumer] == 1
    end

    @testset "Nested tuple outputs" begin
        obj = _nested(1.0)
        obj.x = 2.0
        obj.a = 99.0
        @test obj.d == 12.0
        @test (obj.a, obj.b, obj.c) == (2.0, 4.0, 6.0)
    end

    @testset "A failed grouped copy leaves its outputs and consumers invalid" begin
        obj = _group_failure(2.0)
        a, b = obj.a, obj.b
        obj.x = 1.0
        obj.a = [99.0, 100.0]
        @test obj.c == 199.0
        @test_throws MethodError obj.b
        @test a == [5.0, 6.0]
        @test b == [7.0, 8.0]
        @test all(field -> !ReactiveObjects.isvalid(obj, field), (:a, :b, :c, :d))
        @test ReactiveObjects.data(obj).a === a
        @test ReactiveObjects.data(obj).b === b
        obj.x = 3.0
        @test obj.c == 9.0
        @test obj.d == 21.0
        @test obj.a === a
        @test obj.b === b
    end

    @testset "Forcing a scalar recipe invalidates its consumers too" begin
        obj = _scalar_force(1.0)
        obj.a = 100.0
        @test obj.b == 200.0
        @test ReactiveObjects.compute!(obj, :a) === true
        @test !ReactiveObjects.isvalid(obj, :b)
        @test obj.b == 4.0
    end
end
