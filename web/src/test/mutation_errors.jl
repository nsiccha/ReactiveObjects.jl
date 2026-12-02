@testitem "Mutation failures invalidate affected caches" begin
    using ReactiveObjects, Test

    const copy_failure = ErrorException("deliberate element conversion failure")
    struct CopyValue
        value::Float64
        fail::Bool
    end
    Base.:+(a::CopyValue, b::CopyValue) = a.value + b.value
    Base.convert(::Type{Float64}, x::CopyValue) = x.fail ? throw(copy_failure) : x.value

    @reactive _array_cache(x) = begin
        total = sum(x)
        doubled = 2total
    end

    @reactive _nested_cache(payload) = begin
        total = sum(payload.a) + payload.b
    end

    @reactive _derived_array(x) = begin
        values = [x, 2x]
        total = sum(values)
    end

    @testset "Array copy preserves storage and the original exception" begin
        input = [1.0, 2.0]
        obj = _array_cache(input)
        value = [CopyValue(5.0, false), CopyValue(6.0, true)]
        caught = try
            obj.x = value
            nothing
        catch err
            err
        end
        @test caught === copy_failure
        @test obj.x === input
        @test input == [5.0, 2.0]
        @test !ReactiveObjects.isvalid(obj, :total)
        @test !ReactiveObjects.isvalid(obj, :doubled)
        @test obj.doubled == 14.0
        replacement = [8.0, 9.0]
        @test setproperty!(obj, :x, replacement) === replacement
        @test obj.x === input
        @test obj.doubled == 34.0
    end

    @testset "Broadcast may fail after a partial write" begin
        input = [1.0, 2.0]
        obj = _array_cache(input)
        f(value) = value == 2.0 ? throw(copy_failure) : 5value
        @test_throws ErrorException obj.x .= f.([1.0, 2.0])
        @test obj.x === input
        @test input == [5.0, 2.0]
        @test !ReactiveObjects.isvalid(obj, :total)
        @test obj.total == 7.0
        result = Base.materialize!(Base.dotgetproperty(obj, :x), Base.broadcasted(identity, [3.0, 4.0]))
        @test result === false
        @test obj.total == 7.0
    end

    @testset "Nested tuple copy invalidates the enclosing field's consumers" begin
        input = [1.0, 2.0]
        obj = _nested_cache((a=input, b=1.0))
        @test_throws MethodError obj.payload = (a=[5.0, 6.0], b="bad")
        @test obj.payload.a === input
        @test input == [5.0, 6.0]
        @test !ReactiveObjects.isvalid(obj, :total)
        @test obj.total == 12.0
    end

    @testset "An invalid output stays invalid when its override fails" begin
        obj = _derived_array(1.0)
        obj.x = 2.0
        @test_throws ErrorException obj.values = [CopyValue(9.0, false), CopyValue(6.0, true)]
        @test !ReactiveObjects.isvalid(obj, :values)
        @test !ReactiveObjects.isvalid(obj, :total)
        @test obj.total == 6.0
    end

    @testset "Whole-object copy publishes validity after data" begin
        input = [1.0, 2.0]
        dest = _array_cache(input)
        source = _array_cache([CopyValue(5.0, false), CopyValue(6.0, true)])
        @test_throws ErrorException rcopy!(dest, source)
        @test dest.x === input
        @test dest.x == [5.0, 2.0]
        @test ReactiveObjects.isvalid(dest, :x)
        @test !ReactiveObjects.isvalid(dest, :total)
        @test !ReactiveObjects.isvalid(dest, :doubled)
        @test dest.doubled == 14.0

        source = _array_cache([3.0, 4.0])
        source.x = [5.0, 6.0]
        result = rcopy!(dest, source)
        @test result.x === input
        @test result.total == 7.0
        @test ReactiveObjects.valid(dest) == ReactiveObjects.valid(source)
        @test dest.doubled == 22.0
        @test source.x == [5.0, 6.0]
    end
end
