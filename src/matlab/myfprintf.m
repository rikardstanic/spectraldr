function myfprintf(fid, varargin)
if fid
    fprintf(fid, varargin{:});
end
end

