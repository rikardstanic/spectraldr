% Sample script to demonstrate execution of function [Y, details] = mvu(X, k, varargin)
X = rand(50, 3); % Initialize X here
k = 5; % Initialize k here
anglesStr='angles';
angles=0;
slackStr='slack';
slack=0;
factorStr='factor';
factor=1e-04;
maxiterStr='maxiter';
maxiter=150;


[Y, details] = mvu(X, k, anglesStr, angles, slackStr, slack, factorStr, factor, maxiterStr, maxiter);
