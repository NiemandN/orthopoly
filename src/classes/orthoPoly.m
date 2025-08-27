classdef orthoPoly
    %ORTHOPOLY orthonormal polynomial calibration
    %   This class exploits orthogonal polynomials functions available in
    %   MATLAB (see, for example,
    %   https://it.mathworks.com/help/symbolic/sym.legendrep.html)
    %   to build a matrix of univariate or multivariate orthogonal
    %   polynomials, which can be fed to fitlm or stepwiselm MATLAB
    %   functions, in order to get a polynomial approximation of a
    %   function of which values are sampled in the array y.

    properties
        X    double
        y (:,1) double
        yParams struct
        type string {mustBeMember(type,["Legendre","Chebyshev","Hermite"])} = "Hermite"
    end

    methods
        function obj = orthoPoly(X,y,type)
            %ORTHOPOLY Constructs an instance of this class
            %   obj = orthoPoly(X,y) input: a numerical matrix of
            %   independent variables (X); an array representing the
            %   dependent variable (y). Optional inputs: type which
            %   specifies the type of orthogonal polynomials among 
            %   Legendre, Chebyshev, and Hermite (default).

            if nargin == 3
                obj.type = type;
            end
            X = obj.normalize(X,obj.type);
            [y, yParams] = obj.normalize(y,obj.type);
            obj.X = X;
            obj.y = y;
            obj.yParams = yParams;
        end % end constructor

        function T = polyTable(obj,d)
            %POLYTABLE makes a table of polynomials up to d degree
            %   T = polyTable(obj,d) makes a table of polynomials up to
            %   degree d of multivariate orthogonal polynomials.

            n = size(obj.X,2); % number of variables
            if n == 1
                % call univariate method
                T = obj.polyTableUnivariate(d);
                return
            end
            M = obj.makeExponentMatrix(n,d); % make matrix exponential
            Cnames = obj.makeVarNames(M); % make table column names
            xPoly  = obj.makePoly(obj.X,M,obj.type);
            T = array2table(xPoly);
            T = [T, array2table(obj.y)];
            T.Properties.VariableNames = [transpose(Cnames),"y"];
        end % end polyTable method

        function y = denormalize(obj,x)
            %DENORMALIZE denormalizes according to polynomial type
            %   y = denormalize(x,type) inverts normalization according to
            %   the polynomial type

            mu = obj.yParams.a;
            sigma = obj.yParams.b;
            switch obj.type
                case "Legendre"
                    destdFun = @(x) (x + 1) / 2 * sigma + mu;
                case "Chebyshev"
                    destdFun = @(x) (x + 1) / 2 * sigma + mu;
                otherwise
                    destdFun = @(x) x * sigma + mu;
            end % end switch
            y = destdFun(x);
        end % end denormalize

        function Nc = countPolyCoeff(obj,d)
            %COUNTPOLYCOEFF counts the number of polynomial coefficients
            %   Nc = countPolyCoeff(obj,d) counts the number Nc of
            %   coefficients of a polynomial with degree d, given the
            %   matrix X of variables (see the object property X). Always
            %   use this method before calling polyTable method when the
            %   number of variables in the matrix X is greater of 2 and the
            %   degree is higher than 3. For example with 2 variables the
            %   number of polynomial terms of degree greater than 0 is 14
            %   when d = 4 and 44 when d = 8.

            n = size(obj.X,2);
            M = obj.makeExponentMatrix(n,d);
            Nc = size(M,1);
        end % countPolyCoeff
    end % end public methods

    methods (Access = private)
        function T = polyTableUnivariate(obj,d)
            %POLYTABLEUNIVARIATE makes a table of univariate polynomial
            %   T = polyTableUnivariate(obj,d) makes a table of univariate
            %   orthogonal polynomial upt to degree d.

            xNames = ["x", "x^" + (2:d)];

            switch obj.type
                case "Legendre"
                    polyFun = @(n,x) legendreP(n,x);
                case "Chebyshev"
                    % weighting function w(x) = sqrt(1 ./ sqrt(1 - x.^2 + eps));
                    polyFun = @(n,x) chebyshevT(n,x);
                otherwise
                    % weighting function w(x) = exp(-0.5 * x.^2);
                    polyFun = @(n,x) hermiteH(n,x);
            end % end switch

            xPoly = zeros(length(obj.X),d);
            for ii = 1:d
                xPoly(:,ii) = polyFun(ii,obj.X);
            end % end for ii
            T = [array2table(xPoly), array2table(obj.y)];
            T.Properties.VariableNames = [xNames, "y"];
        end % end polyTableUnivariate method
    end % end private methods

    methods (Static,Access = private)
        function xNames = makeVarNames(M)
            %MAKEVARNAMES makes polynomial variable names
            %   xNames = makeVarNames(M) takes as input the matrix of
            %   polynomial exponents from method makeExponentMatrix and 
            %   generates a string array of the monomial relative to the
            %   polynomial associated to M (e.g. "x1^2", "x1x2^3", etc.) 

            numVar = size(M,2);
            degVar = max(sum(M,2));

            xSchematics = strings(numVar,degVar);
            for ii = 1:numVar
                xSchematics(ii,:) = ["x" + ii, ("x" + ii + "^") + (2:degVar)];
            end
            
            xNames = strings(size(M,1),1);
            for ii = 1:size(M,1)
                xStr = strings(1);
                for jj = 1:numVar
                    if not(M(ii,jj) == 0)
                        xStr = xStr + xSchematics(jj,M(ii,jj));
                    end
                end % end for jj
                xNames(ii) = xStr;
            end % end for ii
        end % end makeVarNames

        function xPoly = makePoly(X,M,type)
            %MAKEPOLY makes an orthogonal polynomial matrix
            %   xPoly = makePoly(X,M,type) makes an orthogonal polynomial
            %   matrix of type "type", consistent with exponent matrix M

            numVar = size(M,2);
            degVar = max(sum(M,2));
            cX = cell(numVar,1);

            switch type
                case "Legendre"
                    polyFun = @(n,x) legendreP(n,x);
                case "Chebyshev"
                    % weighting function w(x) = sqrt(1 ./ sqrt(1 - x.^2 + eps));
                    polyFun = @(n,x) chebyshevT(n,x);
                otherwise
                    % weighting function w(x) = exp(-0.5 * x.^2);
                    polyFun = @(n,x) hermiteH(n,x);
            end % end switch

            % generate orthogonal polynomials
            for ii = 1:numVar
                tmpX = zeros(size(X,1),degVar);
                for jj = 1:degVar
                    tmpX(:,jj) = polyFun(jj,X(:,ii));
                end % end for jj
                cX{ii} = tmpX;
            end % end for ii

            % allocate orthogonal polynomials
            xPoly = zeros(size(X,1),size(M,1));
            for ii = 1:size(M,1)
                tmpX = ones(size(X,1),1);
                for jj = 1:size(M,2)
                    if not(M(ii,jj) == 0)
                        tmpX = cX{jj}(:,M(ii,jj)) .* tmpX;
                    end
                end % end for jj
                xPoly(:,ii) = tmpX;
            end % end for ii
        end % end makePoly

        function [xNorm, xParam] = normalize(x,type)
            %NORMALIZE normalizes array x
            %   xNorm = normalize(x,type) normalizes array x according to
            %   the type of orthogonal polynomial chosen

            switch type
                case "Legendre"
                    stdFun = @(x) 2*(x-min(x)) ./ (max(x)-min(x)) - 1;
                    xParam.a = min(x);
                    xParam.b = max(x) - min(x);
                case "Chebyshev"
                    stdFun = @(x) 2*(x-min(x)) ./ (max(x)-min(x)) - 1;
                    xParam.a = min(x);
                    xParam.b = max(x) - min(x);
                otherwise
                    stdFun = @(x) (x-mean(x)) ./ sqrt(var(x));
                    xParam.a = mean(x);
                    xParam.b = sqrt(var(x));
            end % end switch
            xNorm = stdFun(x);
        end % end normalize
    end % end static, private methods
    
    methods (Static)
        function M = makeExponentMatrix(n,d)
            %MAKEEXPONENTMATRIX makes polynomial exponent matrix
            %   M = makeExponentMatrix(n,d) given the number of
            %   variables n and the polynomial degree d makes the
            %   matrix M where each row has the exponents of a
            %   omogeneous polynomial in n variables and degree d
            %
            %   Example
            %   obj.makeExponentMatrix(2,3)
            %   ans =
            %
            %      1     0
            %      2     0
            %      3     0
            %      0     1
            %      1     1
            %      2     1
            %      0     2
            %      1     2
            %      0     3

            % input validation
            assert(isscalar(n),"n must be a natural number greater than 1")
            assert(n > 1,"n must be a natural number greater than 1")
            assert(n < 13,"n must be lower than 13")
            assert(isscalar(d),"d must be a natural number greater than 1")
            assert(d > 1, "d must be a natural number greater than 1")

            strTkn = strcat('0:',num2str(d));
            strFun = strcat('combinations(',strTkn);
            for ii = 2:n
                strFun = strcat(strFun,',',strTkn);
            end % end for ii
            strFun = strcat(strFun,')');
            M = eval(strFun);
            M = M{:,:}; % convert table to matrix
            % delete rows which sum is greater than d
            M(sum(M,2) > d,:) = [];
            % remove first row which is zero
            M(1,:) = [];
            M = flip(M,2); % flip from left to right
        end % end makeExponentMatrix method
    end % end static methods
end % end classdef