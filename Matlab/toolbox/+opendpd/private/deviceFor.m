function device = deviceFor(project, model, requested, paRunID)
%DEVICEFOR Resolve Device="auto" with the service's own default; explicit devices pass through.
% paRunID is the PA run a DPD trains through, or "".
if requested ~= "auto"
    device = string(requested);
    return
end
module = bridge();
device = string(module.default_device(project.Backend, char(model), char(paRunID)));
end
