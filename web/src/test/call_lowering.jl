@testitem "Reactive calls preserve keyword arguments" begin
    using ReactiveObjects, Test

    _scaled(x; scale) = scale * x
    _kwonly(; value) = value + 1
    _with_offset(f, x; offset) = f(x) + offset

    @reactive _keyword_call(x, scale) = begin
        y = _scaled(x; scale=scale)
        z = y + 1
    end

    @reactive _keyword_splat(x, options) = begin
        y = _scaled(x; options...)
    end

    @reactive _keyword_only(x) = begin
        y = _kwonly(; value=x)
    end

    @reactive _keyword_do(x, offset) = begin
        y = _with_offset(x; offset=offset) do value
            2value
        end
    end

    @reactive _positional_do(x) = begin
        y = map(x) do value
            2value
        end
    end

    @testset "Construction and lazy recomputation" begin
        obj = _keyword_call(2.0, 3.0)
        @test obj.z == 7.0
        obj.x = 4.0
        @test !ReactiveObjects.isvalid(obj, :y)
        @test obj.z == 13.0
        obj.scale = 5.0
        @test obj.z == 21.0
        obj.y = 100.0
        restore!(obj)
        @test obj.z == 21.0
    end

    @testset "Keyword splat and keyword-only call" begin
        obj = _keyword_splat(2.0, (scale=3.0,))
        @test obj.y == 6.0
        obj.options = (scale=4.0,)
        @test obj.y == 8.0
        obj.x = 5.0
        @test obj.y == 20.0

        obj = _keyword_only(2.0)
        @test obj.y == 3.0
        obj.x = 5.0
        @test obj.y == 6.0
    end

    @testset "Do-block callback order" begin
        obj = _keyword_do(2.0, 3.0)
        @test obj.y == 7.0
        obj.x = 4.0
        @test obj.y == 11.0
        obj.offset = 5.0
        @test obj.y == 13.0
        restore!(obj)
        @test obj.y == 13.0

        obj = _positional_do([1.0, 2.0])
        @test obj.y == [2.0, 4.0]
        obj.x = [3.0, 4.0]
        @test obj.y == [6.0, 8.0]
    end
end
